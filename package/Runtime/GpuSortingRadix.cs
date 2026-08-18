using UnityEngine;
using UnityEngine.Assertions;
using UnityEngine.Rendering;

namespace GaussianSplatting.Runtime
{
    // GPU (uint key, uint payload) 8 bit-LSD radix sort, using reduce-then-scan
    // Copyright Thomas Smith 2024, MIT license
    // https://github.com/b0nes164/GPUSorting

    public class GpuSortingRadix : GpuSorting
    {
        //The size of a threadblock partition in the sort
        const uint DEVICE_RADIX_SORT_PARTITION_SIZE = 3840;

        //The size of our radix in bits
        const uint DEVICE_RADIX_SORT_BITS = 8;

        //Number of digits in our radix, 1 << DEVICE_RADIX_SORT_BITS
        const uint DEVICE_RADIX_SORT_RADIX = 256;

        //Number of sorting passes required to sort a 32bit key, KEY_BITS / DEVICE_RADIX_SORT_BITS
        const uint DEVICE_RADIX_SORT_PASSES = 4;

        //Keywords to enable for the shader
        private LocalKeyword m_keyUintKeyword;
        private LocalKeyword m_payloadUintKeyword;
        private LocalKeyword m_ascendKeyword;
        private LocalKeyword m_sortPairKeyword;
        private LocalKeyword m_vulkanKeyword;

        public class SupportResourcesRadix : SupportResources
        {
            public GraphicsBuffer altBuffer;
            public GraphicsBuffer altPayloadBuffer;
            public GraphicsBuffer passHistBuffer;
            public GraphicsBuffer globalHistBuffer;
            public GraphicsBuffer dispatchArgs;

            public static SupportResourcesRadix  Load(uint count)
            {
                //This is threadBlocks * DEVICE_RADIX_SORT_RADIX
                uint scratchBufferSize = DivRoundUp(count, DEVICE_RADIX_SORT_PARTITION_SIZE) * DEVICE_RADIX_SORT_RADIX; 
                uint reducedScratchBufferSize = DEVICE_RADIX_SORT_RADIX * DEVICE_RADIX_SORT_PASSES;

                var target = GraphicsBuffer.Target.Structured;
                var resources = new SupportResourcesRadix 
                {
                    altBuffer = new GraphicsBuffer(target, (int)count, 4) { name = "DeviceRadixAlt" },
                    altPayloadBuffer = new GraphicsBuffer(target, (int)count, 4) { name = "DeviceRadixAltPayload" },
                    passHistBuffer = new GraphicsBuffer(target, (int)scratchBufferSize, 4) { name = "DeviceRadixPassHistogram" },
                    globalHistBuffer = new GraphicsBuffer(target, (int)reducedScratchBufferSize, 4) { name = "DeviceRadixGlobalHistogram" },
                    dispatchArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 3, 4){ name = "DeviceRadixDispatchArgs" },
                };
                return resources;
            }

            public override void Dispose()
            {
                altBuffer?.Dispose();
                altPayloadBuffer?.Dispose();
                passHistBuffer?.Dispose();
                globalHistBuffer?.Dispose();
                dispatchArgs?.Dispose();

                altBuffer = null;
                altPayloadBuffer = null;
                passHistBuffer = null;
                globalHistBuffer = null;
                dispatchArgs = null;
            }
        }

        readonly ComputeShader m_CS;
        readonly int m_KernelInitDeviceRadixSort = -1;
        readonly int m_KernelUpsweep = -1;
        readonly int m_KernelScan = -1;
        readonly int m_KernelDownsweep = -1;
        readonly int m_KernelBuildIndirectArgs = -1;

        readonly bool m_Valid;

        public override bool Valid => m_Valid;

        public GpuSortingRadix(ComputeShader cs)
        {
            m_CS = cs;
            if (cs)
            {
                m_KernelInitDeviceRadixSort = cs.FindKernel("InitDeviceRadixSort");
                m_KernelUpsweep = cs.FindKernel("Upsweep");
                m_KernelScan = cs.FindKernel("Scan");
                m_KernelDownsweep = cs.FindKernel("Downsweep");
                m_KernelBuildIndirectArgs = cs.FindKernel("BuildIndirectArgs");
            }

            m_Valid = m_KernelInitDeviceRadixSort >= 0 &&
                      m_KernelUpsweep >= 0 &&
                      m_KernelScan >= 0 &&
                      m_KernelDownsweep >= 0 &&
                      m_KernelBuildIndirectArgs >= 0;
            if (m_Valid)
            {
                if (!cs.IsSupported(m_KernelInitDeviceRadixSort) ||
                    !cs.IsSupported(m_KernelUpsweep) ||
                    !cs.IsSupported(m_KernelScan) ||
                    !cs.IsSupported(m_KernelDownsweep) || 
                    !cs.IsSupported(m_KernelBuildIndirectArgs))
                {
                    m_Valid = false;
                }
            }

            m_keyUintKeyword = new LocalKeyword(cs, "KEY_UINT");
            m_payloadUintKeyword = new LocalKeyword(cs, "PAYLOAD_UINT");
            m_ascendKeyword = new LocalKeyword(cs, "SHOULD_ASCEND");
            m_sortPairKeyword = new LocalKeyword(cs, "SORT_PAIRS");
            m_vulkanKeyword = new LocalKeyword(cs, "VULKAN");

            cs.EnableKeyword(m_keyUintKeyword);
            cs.EnableKeyword(m_payloadUintKeyword);
            cs.EnableKeyword(m_ascendKeyword);
            cs.EnableKeyword(m_sortPairKeyword);
            if (SystemInfo.graphicsDeviceType == UnityEngine.Rendering.GraphicsDeviceType.Vulkan)
                cs.EnableKeyword(m_vulkanKeyword);
            else
                cs.DisableKeyword(m_vulkanKeyword);
        }

        //Can we remove the last 4 padding without breaking?
        struct SortConstants
        {
            public uint numKeys;                        // The number of keys to sort
            public uint radixShift;                     // The radix shift value for the current pass
            public uint threadBlocks;                   // threadBlocks
            public uint padding0;                       // Padding - unused
        }

        public override void Dispatch(CommandBuffer cmd, Args args)
        {
            Assert.IsTrue(Valid);

            SupportResourcesRadix resources = args.resources as SupportResourcesRadix;
            Assert.IsNotNull(resources);

            GraphicsBuffer srcKeyBuffer = args.inputKeys;
            GraphicsBuffer srcPayloadBuffer = args.inputValues;
            GraphicsBuffer dstKeyBuffer = resources.altBuffer;
            GraphicsBuffer dstPayloadBuffer = resources.altPayloadBuffer;

            SortConstants constants = default;
            constants.numKeys = args.count;
            constants.threadBlocks = DivRoundUp(args.count, DEVICE_RADIX_SORT_PARTITION_SIZE);

            // Setup overall constants
            cmd.SetComputeIntParam(m_CS, "e_numKeys", (int)constants.numKeys);
            cmd.SetComputeIntParam(m_CS, "e_threadBlocks", (int)constants.threadBlocks);
            cmd.SetComputeIntParam(m_CS, "e_useGpuSortCount", 0);

            //Set statically located buffers
            //Upsweep
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep, "b_passHist", resources.passHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep, "b_globalHist", resources.globalHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep, "b_sortCount", resources.dispatchArgs);

            //Scan
            cmd.SetComputeBufferParam(m_CS, m_KernelScan, "b_passHist", resources.passHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelScan, "b_dispatchArgs", resources.dispatchArgs);

            //Downsweep
            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_passHist", resources.passHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_globalHist", resources.globalHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sortCount", resources.dispatchArgs);

            //Clear the global histogram
            cmd.SetComputeBufferParam(m_CS, m_KernelInitDeviceRadixSort, "b_globalHist", resources.globalHistBuffer);
            cmd.DispatchCompute(m_CS, m_KernelInitDeviceRadixSort, 1, 1, 1);

            // Execute the sort algorithm in 8-bit increments
            for (constants.radixShift = 0; constants.radixShift < 32; constants.radixShift += DEVICE_RADIX_SORT_BITS)
            {
                cmd.SetComputeIntParam(m_CS, "e_radixShift", (int)constants.radixShift);

                //Upsweep
                cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep, "b_sort", srcKeyBuffer);
                cmd.DispatchCompute(m_CS, m_KernelUpsweep, (int)constants.threadBlocks, 1, 1);

                // Scan
                cmd.DispatchCompute(m_CS, m_KernelScan, (int)DEVICE_RADIX_SORT_RADIX, 1, 1);

                // Downsweep
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sort", srcKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sortPayload", srcPayloadBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_alt", dstKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_altPayload", dstPayloadBuffer);
                cmd.DispatchCompute(m_CS, m_KernelDownsweep, (int)constants.threadBlocks, 1, 1);

                // Swap
                (srcKeyBuffer, dstKeyBuffer) = (dstKeyBuffer, srcKeyBuffer);
                (srcPayloadBuffer, dstPayloadBuffer) = (dstPayloadBuffer, srcPayloadBuffer);
            }
        }

        public override void DispatchIndirect(CommandBuffer cmd, Args args, GraphicsBuffer sortCountBuffer)
        {
            Assert.IsTrue(Valid);

            SupportResourcesRadix resources = args.resources as SupportResourcesRadix;
            Assert.IsNotNull(resources);

            GraphicsBuffer srcKeyBuffer = args.inputKeys;
            GraphicsBuffer srcPayloadBuffer = args.inputValues;
            GraphicsBuffer dstKeyBuffer = resources.altBuffer;
            GraphicsBuffer dstPayloadBuffer = resources.altPayloadBuffer;

            uint maxCount = args.count;
            uint maxThreadBlocks = DivRoundUp(maxCount, DEVICE_RADIX_SORT_PARTITION_SIZE);

            // Keep max width for histogram layout.
            cmd.SetComputeIntParam(m_CS, "e_numKeys", (int)maxCount);
            cmd.SetComputeIntParam(m_CS, "e_threadBlocks", (int)maxThreadBlocks);
            cmd.SetComputeIntParam(m_CS, "e_useGpuSortCount", 1);

            // Build indirect args on GPU
            cmd.SetComputeBufferParam(m_CS, m_KernelBuildIndirectArgs, "b_sortCount", sortCountBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelBuildIndirectArgs, "b_dispatchArgs", resources.dispatchArgs);
            cmd.DispatchCompute(m_CS, m_KernelBuildIndirectArgs, 1, 1, 1);

            // Bind size buffers to the kernels
            cmd.SetComputeBufferParam(m_CS, m_KernelScan, "b_dispatchArgs", resources.dispatchArgs);
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep,   "b_sortCount", sortCountBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sortCount", sortCountBuffer);

            // Static buffers for sort kernels
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep,   "b_passHist", resources.passHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep,   "b_globalHist", resources.globalHistBuffer);

            cmd.SetComputeBufferParam(m_CS, m_KernelScan,      "b_passHist", resources.passHistBuffer);

            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_passHist", resources.passHistBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_globalHist", resources.globalHistBuffer);

            // Clear global histogram
            cmd.SetComputeBufferParam(m_CS, m_KernelInitDeviceRadixSort, "b_globalHist", resources.globalHistBuffer);
            cmd.DispatchCompute(m_CS, m_KernelInitDeviceRadixSort, 1, 1, 1);

            // Execute the sort algorithm in 8-bit increments
            for (uint radixShift = 0; radixShift < 32; radixShift += DEVICE_RADIX_SORT_BITS)
            {
                cmd.SetComputeIntParam(m_CS, "e_radixShift", (int)radixShift);

                // Upsweep (INDIRECT)
                cmd.SetComputeBufferParam(m_CS, m_KernelUpsweep, "b_sort", srcKeyBuffer);
                cmd.DispatchCompute(m_CS, m_KernelUpsweep, resources.dispatchArgs, 0);

                // Scan (fixed 256 groups)
                cmd.DispatchCompute(m_CS, m_KernelScan, (int)DEVICE_RADIX_SORT_RADIX, 1, 1);

                // Downsweep (INDIRECT)
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sort", srcKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_sortPayload", srcPayloadBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_alt", dstKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelDownsweep, "b_altPayload", dstPayloadBuffer);
                cmd.DispatchCompute(m_CS, m_KernelDownsweep, resources.dispatchArgs, 0);

                // Swap
                (srcKeyBuffer, dstKeyBuffer) = (dstKeyBuffer, srcKeyBuffer);
                (srcPayloadBuffer, dstPayloadBuffer) = (dstPayloadBuffer, srcPayloadBuffer);
            }
        }
    }
}
