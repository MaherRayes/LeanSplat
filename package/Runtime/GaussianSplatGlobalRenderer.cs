using System;
using UnityEngine;
using UnityEngine.Rendering;
using static GaussianSplatting.Runtime.GaussianSplatGlobalSettings;

namespace GaussianSplatting.Runtime
{
    sealed class GaussianSplatGlobalRenderer : IDisposable
    {
        public GraphicsBuffer sortkeys;
        public GraphicsBuffer sortDistances;
        public GraphicsBuffer viewData;
        public GraphicsBuffer indexBuffer;
        public GraphicsBuffer drawArgs;
        public GraphicsBuffer visibleCount;
        public GraphicsBuffer visibleDispatchArgs;
        public GraphicsBuffer VisibleMask;
        public GraphicsBuffer GroupCounts;
        public GraphicsBuffer GroupOffsets;
        public GraphicsBuffer BlockSums;
        public GraphicsBuffer CullBase;
        

        readonly MaterialPropertyBlock m_Mpb = new();
        public MaterialPropertyBlock mpb => m_Mpb;

        public int m_FrameCounter;

        bool m_CullDataValid;

        bool m_StableCulling;

        public bool HasValidCullData =>
            m_CullDataValid &&
            visibleCount != null &&
            visibleDispatchArgs != null &&
            drawArgs != null;

        GpuSorting m_Sorter;
        GpuSorting.Args m_SorterArgs;
        int m_Capacity;
        int m_Count;
        SortMode m_SortMode;
        ComputeShader m_CSSplatUtilities;

        public bool EnsureCapacity(int totalSplatCount, int sortKeysBits, bool stableCulling, SortMode resolvedSortMode, ComputeShader splatUtilities)
        {
            m_Count = totalSplatCount;
            m_SorterArgs.sortKeysBits = sortKeysBits;

            bool sorterMatchesMode = resolvedSortMode == SortMode.Radix
                ? m_Sorter is GpuSortingRadix
                : m_Sorter is GpuSortingFFX;

            bool resourcesMatchMode = resolvedSortMode == SortMode.Radix
                ? m_SorterArgs.resources is GpuSortingRadix.SupportResourcesRadix
                : m_SorterArgs.resources is GpuSortingFFX.SupportResourcesFFX;

            bool stableCullingMatchMode = m_StableCulling == stableCulling;

            if (totalSplatCount <= 0)
                return false;

            bool needsRecreate =
                sortkeys == null ||
                sortDistances == null ||
                viewData == null ||
                visibleCount == null ||
                visibleDispatchArgs == null ||
                drawArgs == null ||
                totalSplatCount > m_Capacity ||
                splatUtilities == null ||
                !sorterMatchesMode ||
                !resourcesMatchMode ||
                !stableCullingMatchMode;

            if (!needsRecreate)
            {
                bool changedCount = m_SorterArgs.count != (uint)m_Count;
                if (changedCount)
                {
                    m_SorterArgs.count = (uint)m_Count;
                    m_CullDataValid = false;
                }
                return changedCount;
            }

            //dispose of old buffers
            DisposeBuffers();

            m_SortMode = resolvedSortMode;
            m_CSSplatUtilities = splatUtilities;
            m_Capacity = totalSplatCount;
            m_StableCulling = stableCulling;

            //initialize global buffers
            sortDistances = new GraphicsBuffer(GraphicsBuffer.Target.Structured, totalSplatCount, 4) { name = "GlobalGaussianSplatSortDistances" };
            sortkeys = new GraphicsBuffer(GraphicsBuffer.Target.Structured, totalSplatCount, 4) { name = "GlobalGaussianSplatSortIndices" };
            viewData = new GraphicsBuffer(GraphicsBuffer.Target.Structured, m_Capacity, GaussianSplatRenderer.kGpuViewDataSize) { name = "GlobalGaussianSplatViewData" };
            drawArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 5, 4){ name = "GlobalGaussianDrawArgs" };
            
            visibleCount = new GraphicsBuffer(GraphicsBuffer.Target.Raw | GraphicsBuffer.Target.CopySource, 1, 4) { name = "GlobalGaussianVisibleCount" };
            visibleDispatchArgs = new GraphicsBuffer(GraphicsBuffer.Target.IndirectArguments | GraphicsBuffer.Target.Raw, 3, 4){ name = "GlobalGaussianVisibleDispatchArgs" };
            if(stableCulling){
                const int kCullGroup = 256;
                int maxGroups = (totalSplatCount + kCullGroup - 1) / kCullGroup;
                VisibleMask  = new GraphicsBuffer(GraphicsBuffer.Target.Structured, maxGroups * (kCullGroup / 32), 4) { name = "GlobalGaussianStableVisibleMask" };
                GroupCounts  = new GraphicsBuffer(GraphicsBuffer.Target.Structured, maxGroups, 4) { name = "GlobalGaussianStableGroupCounts" };
                GroupOffsets = new GraphicsBuffer(GraphicsBuffer.Target.Structured, maxGroups, 4) { name = "GlobalGaussianStableGroupOffsets" };
                //BlockSums    = new GraphicsBuffer(GraphicsBuffer.Target.Structured, maxBlocks, 4);
                //CullBase     = new GraphicsBuffer(GraphicsBuffer.Target.Structured, 1, 4);
            }

            m_CullDataValid = false;

            //ensure sorter
            if (m_SortMode == SortMode.Radix)
                m_Sorter = new GpuSortingRadix(m_CSSplatUtilities);
            else
                m_Sorter = new GpuSortingFFX(m_CSSplatUtilities);

            m_SorterArgs.inputKeys = sortDistances;
            m_SorterArgs.inputValues = sortkeys;
            m_SorterArgs.count = (uint)totalSplatCount;

            if (m_Sorter.Valid)
            {
                if (m_SortMode == SortMode.Radix)
                    m_SorterArgs.resources = GpuSortingRadix.SupportResourcesRadix.Load((uint)totalSplatCount);
                else
                    m_SorterArgs.resources = GpuSortingFFX.SupportResourcesFFX.Load((uint)totalSplatCount);
            }

            //initialize quad index buffer

            indexBuffer = new GraphicsBuffer(GraphicsBuffer.Target.Index, 36, 2);
            // cube indices, most often we use only the first quad
            indexBuffer.SetData(new ushort[]
            {
                0, 1, 2, 1, 3, 2,
                4, 6, 5, 5, 6, 7,
                0, 2, 4, 4, 2, 6,
                1, 5, 3, 5, 7, 3,
                0, 4, 1, 4, 5, 1,
                2, 3, 6, 3, 7, 6
            });

            return true;
        }

        public void SetupSortKeys(CommandBuffer cmd, int bits, float scale, float offset)
        {
            cmd.SetComputeIntParam(m_CSSplatUtilities, GaussianSplatRenderer.Props.GlobalSortKeyBits, bits);
            cmd.SetComputeFloatParam(m_CSSplatUtilities, GaussianSplatRenderer.Props.GlobalSortDepthScale, scale);
            cmd.SetComputeFloatParam(m_CSSplatUtilities, GaussianSplatRenderer.Props.GlobalSortDepthOffset, offset);
        }

        public void BeginCulling(CommandBuffer cmd)
        {
            int kernel = (int)GaussianSplatRenderer.KernelIndices.ClearVisibleKeyCount;
            cmd.SetComputeBufferParam(m_CSSplatUtilities, kernel, GaussianSplatRenderer.Props.VisibleKeyCount, visibleCount);
            cmd.DispatchCompute(m_CSSplatUtilities, kernel, 1, 1, 1);
            m_CullDataValid = false;
        }

        public void FinishCulling(CommandBuffer cmd)
        {
            int kernel = (int)GaussianSplatRenderer.KernelIndices.BuildVisibleIndirectArgs;
            cmd.SetComputeIntParam(m_CSSplatUtilities, GaussianSplatRenderer.Props.SplatCount, m_Count);
            cmd.SetComputeBufferParam(m_CSSplatUtilities, kernel, GaussianSplatRenderer.Props.VisibleKeyCount, visibleCount);
            cmd.SetComputeBufferParam(m_CSSplatUtilities, kernel, GaussianSplatRenderer.Props.ArgsDispatchVisible, visibleDispatchArgs);
            cmd.SetComputeBufferParam(m_CSSplatUtilities, kernel, GaussianSplatRenderer.Props.ArgsDrawQuad, drawArgs);
            cmd.DispatchCompute(m_CSSplatUtilities, kernel, 1, 1, 1);

            SortPointsInternal(cmd, visibleCount);
            m_CullDataValid = true;
        }

        public void InvalidateCullData()
        {
            m_CullDataValid = false;
        }

        public void InitSortKeys(CommandBuffer cmd)
        {

            if (m_Count <= 0)
                return;

            // init keys buffer to splat indices
            int kernel = (int)GaussianSplatRenderer.KernelIndices.SetIndices;
            cmd.SetComputeBufferParam(m_CSSplatUtilities, kernel, GaussianSplatRenderer.Props.SplatSortKeys, sortkeys);
            cmd.SetComputeIntParam(m_CSSplatUtilities, GaussianSplatRenderer.Props.SplatCount, m_Count);
            m_CSSplatUtilities.GetKernelThreadGroupSizes(kernel, out uint gsX, out _, out _);
            cmd.DispatchCompute(m_CSSplatUtilities, kernel, (m_Count + (int)gsX - 1) / (int)gsX, 1, 1);

        }

        public void SortPointsGlobal(CommandBuffer cmd)
        {
            SortPointsInternal(cmd, null);
        }

        void SortPointsInternal(CommandBuffer cmd, GraphicsBuffer countBuffer)
        {
            if (m_Count <= 0)
                return;

            if (countBuffer == null)
                m_Sorter.Dispatch(cmd, m_SorterArgs);
            else
                m_Sorter.DispatchIndirect(cmd, m_SorterArgs, countBuffer);
        }

        public void ResetSorter()
        {
            m_FrameCounter = 0;

            // dispose of sort-mode-specific resources
            m_SorterArgs.resources?.Dispose();
            m_SorterArgs.resources = null;

            // force recreation of the sorter
            m_Sorter = null;

            m_CullDataValid = false;
        }

        internal void DisposeBuffers()
        {
            sortkeys?.Dispose();
            sortDistances?.Dispose();
            viewData?.Dispose();
            indexBuffer?.Dispose();
            m_SorterArgs.resources?.Dispose();
            drawArgs?.Dispose();
            visibleCount?.Dispose();
            visibleDispatchArgs?.Dispose();
            VisibleMask?.Dispose();
            GroupCounts?.Dispose();
            GroupOffsets?.Dispose();
            BlockSums?.Dispose();  
            CullBase?.Dispose();  

            
            sortkeys = null;
            sortDistances = null;
            viewData = null;
            indexBuffer = null;
            m_SorterArgs.resources = null;
            drawArgs = null;
            m_Sorter = null;
            visibleCount = null;
            visibleDispatchArgs = null;
            VisibleMask = null;
            GroupCounts = null;
            GroupOffsets = null;
            BlockSums = null;
            CullBase = null;
        }

        public void Dispose()
        {
            DisposeBuffers();

            m_CullDataValid = false;

            m_Capacity = 0;
            m_Count = 0;
            m_FrameCounter = 0;
        }
    }

}