using UnityEngine;
using UnityEngine.Assertions;
using UnityEngine.Rendering;

namespace GaussianSplatting.Runtime
{
    // GPU (uint key, uint payload) 8 bit-LSD radix sort, using reduce-then-scan
    // Copyright Thomas Smith 2023, MIT license
    // https://github.com/b0nes164/GPUSorting
    // Original integration with GS Plugin by brendan-duncan
    // https://github.com/brendan-duncan/UnityGaussianSplatting


    public class GpuSortingFFX : GpuSorting
    {
        // These need to match constants in the compute shader
        const uint FFX_PARALLELSORT_ELEMENTS_PER_THREAD = 4;
        const uint FFX_PARALLELSORT_THREADGROUP_SIZE = 128;
        const int FFX_PARALLELSORT_SORT_BITS_PER_PASS = 4;
        const uint FFX_PARALLELSORT_SORT_BIN_COUNT = 1u << FFX_PARALLELSORT_SORT_BITS_PER_PASS;
        // The maximum number of thread groups to run in parallel. Modifying this value can help or hurt GPU occupancy,
        // but is very hardware class specific
        const uint FFX_PARALLELSORT_MAX_THREADGROUPS_TO_RUN = 800;

        const int kIndirectConstantsSize = 32;
        static readonly int s_IndirectConstantsID = Shader.PropertyToID("cbParallelSortIndirect");

        public class SupportResourcesFFX : SupportResources
        {
            public GraphicsBuffer sortScratchBuffer;
            public GraphicsBuffer payloadScratchBuffer;
            public GraphicsBuffer scratchBuffer;
            public GraphicsBuffer scratchBufferTemp;
            public GraphicsBuffer reducedScratchBuffer;
            public GraphicsBuffer reducedScratchBufferTemp;
            public GraphicsBuffer dispatchArgs;
            public GraphicsBuffer indirectConstantsWrite;
            public GraphicsBuffer indirectConstantsRead;

            public static SupportResourcesFFX Load(uint count)
            {
                uint blockSize = FFX_PARALLELSORT_ELEMENTS_PER_THREAD * FFX_PARALLELSORT_THREADGROUP_SIZE;
                uint numBlocks = DivRoundUp(count, blockSize);
                uint numReducedBlocks = DivRoundUp(numBlocks, blockSize);

                uint scratchBufferSize = FFX_PARALLELSORT_SORT_BIN_COUNT * numBlocks;
                uint reduceScratchBufferSize = FFX_PARALLELSORT_SORT_BIN_COUNT * numReducedBlocks;

                var target = GraphicsBuffer.Target.Structured;
                var resources = new SupportResourcesFFX
                {
                    sortScratchBuffer = new GraphicsBuffer(target, (int)count, 4) { name = "FfxSortSortScratch" },
                    payloadScratchBuffer = new GraphicsBuffer(target, (int)count, 4) { name = "FfxSortPayloadScratch" },
                    scratchBuffer = new GraphicsBuffer(target | GraphicsBuffer.Target.CopySource, (int)scratchBufferSize, 4) { name = "FfxSortScratch" },
                    reducedScratchBuffer = new GraphicsBuffer(target | GraphicsBuffer.Target.CopySource, (int)reduceScratchBufferSize, 4) { name = "FfxSortReducedScratch" },
                    dispatchArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 6, 4) { name = "FfxSortDispatchArgs" },
                    indirectConstantsWrite = new GraphicsBuffer(GraphicsBuffer.Target.Structured | GraphicsBuffer.Target.CopySource, 8, 4) { name = "FfxSortIndirectConstants_WRITE" },
                    indirectConstantsRead = new GraphicsBuffer(GraphicsBuffer.Target.Constant | GraphicsBuffer.Target.CopyDestination, 8, 4) { name = "FfxSortIndirectConstants_READ" },
                };
                resources.indirectConstantsRead.SetData(new uint[8]);
                return resources;
            }

            public override void Dispose()
            {
                sortScratchBuffer?.Dispose();
                payloadScratchBuffer?.Dispose();
                scratchBuffer?.Dispose();
                scratchBufferTemp?.Dispose();
                reducedScratchBuffer?.Dispose();
                reducedScratchBufferTemp?.Dispose();
                dispatchArgs?.Dispose();
                indirectConstantsWrite?.Dispose();
                indirectConstantsRead?.Dispose();

                sortScratchBuffer = null;
                payloadScratchBuffer = null;
                scratchBuffer = null;
                scratchBufferTemp = null;
                reducedScratchBuffer = null;
                reducedScratchBufferTemp = null;
                dispatchArgs = null;
                indirectConstantsWrite = null;
                indirectConstantsRead = null;
            }
        }

        readonly ComputeShader m_CS;
        readonly int m_KernelReduce = -1;
        readonly int m_KernelScanAdd = -1;
        readonly int m_KernelScan = -1;
        readonly int m_KernelScatter = -1;
        readonly int m_KernelSum = -1;
        readonly int m_KernelBuildIndirectArgs = -1;

        readonly bool m_Valid;

        public override bool Valid => m_Valid;

        public GpuSortingFFX(ComputeShader cs)
        {
            m_CS = cs;
            if (cs)
            {
                m_KernelReduce = cs.FindKernel("FfxParallelSortReduce");
                m_KernelScanAdd = cs.FindKernel("FfxParallelSortScanAdd");
                m_KernelScan = cs.FindKernel("FfxParallelSortScan");
                m_KernelScatter = cs.FindKernel("FfxParallelSortScatter");
                m_KernelSum = cs.FindKernel("FfxParallelSortCount");
                m_KernelBuildIndirectArgs = cs.FindKernel("FfxBuildIndirectArgs");
            }

            m_Valid = m_KernelReduce >= 0 &&
                      m_KernelScanAdd >= 0 &&
                      m_KernelScan >= 0 &&
                      m_KernelScatter >= 0 &&
                      m_KernelSum >= 0 &&
                      m_KernelBuildIndirectArgs >= 0;
            if (m_Valid)
            {
                if (!cs.IsSupported(m_KernelReduce) ||
                    !cs.IsSupported(m_KernelScanAdd) ||
                    !cs.IsSupported(m_KernelScan) ||
                    !cs.IsSupported(m_KernelScatter) ||
                    !cs.IsSupported(m_KernelSum) ||
                    !cs.IsSupported(m_KernelBuildIndirectArgs))
                {
                    m_Valid = false;
                }
            }
        }

        readonly struct DispatchPlan
        {
            public readonly GraphicsBuffer args;
            public readonly int sortGroups;
            public readonly int reduceGroups;

            public bool indirect => args != null;

            public DispatchPlan(int sortGroups, int reduceGroups)
            {
                args = null;
                this.sortGroups = sortGroups;
                this.reduceGroups = reduceGroups;
            }

            public DispatchPlan(GraphicsBuffer args)
            {
                this.args = args;
                sortGroups = 0;
                reduceGroups = 0;
            }
        }

        void DispatchStage(CommandBuffer cmd, int kernel, in DispatchPlan plan, bool reduced)
        {
            if (plan.indirect)
                cmd.DispatchCompute(m_CS, kernel, plan.args, reduced ? 12u : 0u);
            else
                cmd.DispatchCompute(m_CS, kernel, reduced ? plan.reduceGroups : plan.sortGroups, 1, 1);
        }

        static GraphicsBuffer EnsureReadBuffer(GraphicsBuffer source, ref GraphicsBuffer readBuffer, string name)
        {
            if (readBuffer == null || readBuffer.count != source.count || readBuffer.stride != source.stride)
            {
                readBuffer?.Dispose();
                readBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Structured | GraphicsBuffer.Target.CopyDestination,
                    source.count, source.stride) { name = name };
            }

            return readBuffer;
        }

        static void PrepareReadBuffers(SupportResourcesFFX resources, bool copyReadBuffers,
            out GraphicsBuffer scratchBufferRead, out GraphicsBuffer reducedScratchBufferRead)
        {
            scratchBufferRead = resources.scratchBuffer;
            reducedScratchBufferRead = resources.reducedScratchBuffer;

            if (!copyReadBuffers)
                return;

            scratchBufferRead = EnsureReadBuffer(resources.scratchBuffer, ref resources.scratchBufferTemp, "scratchBuffer_READ");
            reducedScratchBufferRead = EnsureReadBuffer(resources.reducedScratchBuffer,
                ref resources.reducedScratchBufferTemp, "reducedScratchBuffer_READ");
        }

        void RunSortPasses(CommandBuffer cmd, Args args, SupportResourcesFFX resources, in DispatchPlan plan)
        {
            GraphicsBuffer srcKeyBuffer = args.inputKeys;
            GraphicsBuffer srcPayloadBuffer = args.inputValues;
            GraphicsBuffer dstKeyBuffer = resources.sortScratchBuffer;
            GraphicsBuffer dstPayloadBuffer = resources.payloadScratchBuffer;

            bool copyReadBuffers = GaussianSplatPlatform.IsWebGPU;
            PrepareReadBuffers(resources, copyReadBuffers, out GraphicsBuffer scratchBufferRead,
                out GraphicsBuffer reducedScratchBufferRead);

            for (uint shift = 0; shift < 32; shift += FFX_PARALLELSORT_SORT_BITS_PER_PASS)
            {
                cmd.SetComputeIntParam(m_CS, "shift", (int)shift);

                // Sum
                cmd.SetComputeBufferParam(m_CS, m_KernelSum, "rw_source_keys", srcKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelSum, "rw_sum_table", resources.scratchBuffer);
                DispatchStage(cmd, m_KernelSum, plan, false);

                // Reduce
                cmd.SetComputeBufferParam(m_CS, m_KernelReduce, "rw_sum_table", resources.scratchBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelReduce, "rw_reduce_table", resources.reducedScratchBuffer);
                DispatchStage(cmd, m_KernelReduce, plan, true);

                // Scan
                if (copyReadBuffers)
                    cmd.CopyBuffer(resources.reducedScratchBuffer, reducedScratchBufferRead);

                cmd.SetComputeBufferParam(m_CS, m_KernelScan, "rw_scan_source", reducedScratchBufferRead);
                cmd.SetComputeBufferParam(m_CS, m_KernelScan, "rw_scan_dest", resources.reducedScratchBuffer);
                cmd.DispatchCompute(m_CS, m_KernelScan, 1, 1, 1);

                // Scan add
                if (copyReadBuffers)
                    cmd.CopyBuffer(resources.scratchBuffer, scratchBufferRead);

                cmd.SetComputeBufferParam(m_CS, m_KernelScanAdd, "rw_scan_source", scratchBufferRead);
                cmd.SetComputeBufferParam(m_CS, m_KernelScanAdd, "rw_scan_dest", resources.scratchBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelScanAdd, "rw_scan_scratch", resources.reducedScratchBuffer);
                DispatchStage(cmd, m_KernelScanAdd, plan, true);

                // Scatter
                cmd.SetComputeBufferParam(m_CS, m_KernelScatter, "rw_source_keys", srcKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelScatter, "rw_dest_keys", dstKeyBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelScatter, "rw_sum_table", resources.scratchBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelScatter, "rw_source_payloads", srcPayloadBuffer);
                cmd.SetComputeBufferParam(m_CS, m_KernelScatter, "rw_dest_payloads", dstPayloadBuffer);
                DispatchStage(cmd, m_KernelScatter, plan, false);

                (srcKeyBuffer, dstKeyBuffer) = (dstKeyBuffer, srcKeyBuffer);
                (srcPayloadBuffer, dstPayloadBuffer) = (dstPayloadBuffer, srcPayloadBuffer);
            }
        }

        public override void Dispatch(CommandBuffer cmd, Args args)
        {
            Assert.IsTrue(Valid);

            SupportResourcesFFX resources = args.resources as SupportResourcesFFX;
            Assert.IsNotNull(resources);

            if (args.count == 0)
                return;

            uint blockSize = FFX_PARALLELSORT_ELEMENTS_PER_THREAD * FFX_PARALLELSORT_THREADGROUP_SIZE;
            uint numBlocks = DivRoundUp(args.count, blockSize);
            uint numThreadGroups = FFX_PARALLELSORT_MAX_THREADGROUPS_TO_RUN;
            uint blocksPerThreadGroup = numBlocks / numThreadGroups;
            uint additionalBlockGroups = numBlocks % numThreadGroups;

            if (numBlocks < numThreadGroups)
            {
                blocksPerThreadGroup = 1;
                numThreadGroups = numBlocks;
                additionalBlockGroups = 0;
            }

            uint numReducedThreadGroups = FFX_PARALLELSORT_SORT_BIN_COUNT *
                (blockSize > numThreadGroups ? 1 : DivRoundUp(numThreadGroups, blockSize));
            uint numReduceThreadGroupsPerBin = numReducedThreadGroups / FFX_PARALLELSORT_SORT_BIN_COUNT;

            cmd.SetComputeIntParam(m_CS, "_FfxUseGpuSortCount", 0);
            cmd.SetComputeConstantBufferParam(m_CS, s_IndirectConstantsID,
                resources.indirectConstantsRead, 0, kIndirectConstantsSize);

            cmd.SetComputeIntParam(m_CS, "numKeys", (int)args.count);
            cmd.SetComputeIntParam(m_CS, "numBlocksPerThreadGroup", (int)blocksPerThreadGroup);
            cmd.SetComputeIntParam(m_CS, "numThreadGroups", (int)numThreadGroups);
            cmd.SetComputeIntParam(m_CS, "numThreadGroupsWithAdditionalBlocks", (int)additionalBlockGroups);
            cmd.SetComputeIntParam(m_CS, "numReduceThreadgroupPerBin", (int)numReduceThreadGroupsPerBin);
            cmd.SetComputeIntParam(m_CS, "numScanValues", (int)numReducedThreadGroups);

            DispatchPlan plan = new((int)numThreadGroups, (int)numReducedThreadGroups);
            RunSortPasses(cmd, args, resources, plan);
        }

        public override void DispatchIndirect(CommandBuffer cmd, Args args, GraphicsBuffer sortCountBuffer)
        {
            Assert.IsTrue(Valid);

            SupportResourcesFFX resources = args.resources as SupportResourcesFFX;
            Assert.IsNotNull(resources);
            Assert.IsNotNull(sortCountBuffer);

            cmd.SetComputeIntParam(m_CS, "_FfxUseGpuSortCount", 1);
            cmd.SetComputeIntParam(m_CS, "_FfxMaxNumKeys", (int)args.count);
            cmd.SetComputeBufferParam(m_CS, m_KernelBuildIndirectArgs, "_FfxSortCount", sortCountBuffer);
            cmd.SetComputeBufferParam(m_CS, m_KernelBuildIndirectArgs, "_FfxIndirectConstantsOut",
                resources.indirectConstantsWrite);
            cmd.SetComputeBufferParam(m_CS, m_KernelBuildIndirectArgs, "_FfxDispatchArgs", resources.dispatchArgs);
            cmd.DispatchCompute(m_CS, m_KernelBuildIndirectArgs, 1, 1, 1);

            cmd.CopyBuffer(resources.indirectConstantsWrite, resources.indirectConstantsRead);
            cmd.SetComputeConstantBufferParam(m_CS, s_IndirectConstantsID,
                resources.indirectConstantsRead, 0, kIndirectConstantsSize);

            DispatchPlan plan = new(resources.dispatchArgs);
            RunSortPasses(cmd, args, resources, plan);
        }
    }
}
