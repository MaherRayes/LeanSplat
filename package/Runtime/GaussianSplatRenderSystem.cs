using System.Collections.Generic;
using System.Diagnostics;
using Unity.Profiling;
using Unity.Profiling.LowLevel;
using UnityEngine;
using UnityEngine.Experimental.Rendering;
using UnityEngine.Rendering;
using static GaussianSplatting.Runtime.GaussianSplatGlobalSettings;

namespace GaussianSplatting.Runtime
{
    static class GaussianSplatPlatform
    {
        public static bool IsRadixSupported =>
            SystemInfo.graphicsDeviceType == GraphicsDeviceType.Direct3D12 ||
            SystemInfo.graphicsDeviceType == GraphicsDeviceType.Vulkan;

        public static SortMode ResolveSortMode(SortMode requested) =>
            IsRadixSupported ? requested : SortMode.FFX;

        public static bool IsWebGPU
        {
            get
            {
#if UNITY_6000_0_OR_NEWER
                return SystemInfo.graphicsDeviceType == GraphicsDeviceType.WebGPU;
#else
                return false;
#endif
            }
        }
    }

    class GaussianSplatRenderSystem
    {

        struct SplatBatchItem
        {
            public GaussianSplatRenderer renderer;
            public MaterialPropertyBlock mpb;
            public int offset;
            public int count;
        }

        // ReSharper disable MemberCanBePrivate.Global - used by HDRP/URP features that are not always compiled
        internal static readonly ProfilerMarker s_ProfDraw = new(ProfilerCategory.Render, "GaussianSplat.Draw", MarkerFlags.SampleGPU);
        internal static readonly ProfilerMarker s_ProfCompose = new(ProfilerCategory.Render, "GaussianSplat.Compose", MarkerFlags.SampleGPU);
        internal static readonly ProfilerMarker s_ProfCalcView = new(ProfilerCategory.Render, "GaussianSplat.CalcView", MarkerFlags.SampleGPU);
        // ReSharper restore MemberCanBePrivate.Global

        public static GaussianSplatRenderSystem instance => ms_Instance ??= new GaussianSplatRenderSystem();
        static GaussianSplatRenderSystem ms_Instance;
        static float SplatColorScaleLowPrecision = 1.0f;

        readonly Dictionary<GaussianSplatRenderer, SplatBatchItem> m_Splats = new();
        readonly HashSet<Camera> m_CameraCommandBuffersDone = new();
        readonly List<SplatBatchItem> m_ActiveSplats = new();
        internal readonly GaussianSplatGlobalRenderer m_GlobalRenderer = new();

        int m_TotalSplatCount = 0;
        public GaussianSplatGlobalSettings m_GlobalSettings;
        CommandBuffer m_CommandBuffer;

        public void RegisterSplat(GaussianSplatRenderer r)
        {
            if (m_Splats.Count == 0)
            {
                if (GraphicsSettings.currentRenderPipeline == null)
                    Camera.onPreCull += OnPreCullCamera;
            }

            SplatBatchItem splatItem = new SplatBatchItem();
            splatItem.renderer = r;
            splatItem.mpb = new MaterialPropertyBlock();
            //splatItem.count = r.splatCount;
            //splatItem.offset = m_TotalSplatCount;

            //m_TotalSplatCount += r.splatCount;

            m_Splats.Add(r, splatItem);
        }

        public void UnregisterSplat(GaussianSplatRenderer r)
        {
            if (!m_Splats.ContainsKey(r))
                return;
            m_Splats.Remove(r);
            if (m_Splats.Count == 0)
            {
                if (m_CameraCommandBuffersDone != null)
                {
                    if (m_CommandBuffer != null)
                    {
                        foreach (var cam in m_CameraCommandBuffersDone)
                        {
                            if (cam)
                                cam.RemoveCommandBuffer(CameraEvent.AfterForwardAlpha, m_CommandBuffer);
                        }
                    }
                    m_CameraCommandBuffersDone.Clear();
                }

                m_ActiveSplats.Clear();
                m_GlobalRenderer?.Dispose();
                m_CommandBuffer?.Dispose();
                m_CommandBuffer = null;
                Camera.onPreCull -= OnPreCullCamera;
            }
        }

        public void RegisterGlobalSettings(GaussianSplatGlobalSettings globalSettings)
        {
            m_GlobalSettings = globalSettings;
        }

        public void UnregisterGlobalSettings(GaussianSplatGlobalSettings globalSettings)
        {
            if (m_GlobalSettings == globalSettings)
                m_GlobalSettings = null;
        }

        // ReSharper disable once MemberCanBePrivate.Global - used by HDRP/URP features that are not always compiled
        public bool GatherSplatsForCamera(Camera cam)
        {
            if (cam.cameraType == CameraType.Preview)
                return false;

            var strategy = m_GlobalSettings != null ? m_GlobalSettings.m_RenderStrategy : SplatRenderStrategy.PerObject;
            // gather all active & valid splat objects
            m_ActiveSplats.Clear();
            m_TotalSplatCount = 0;
            foreach (var kvp in m_Splats)
            {
                var gs = kvp.Key;
                if (gs == null || !gs.isActiveAndEnabled || !gs.HasValidAsset || !gs.HasValidRenderSetup)
                    continue;

                var splatItem = kvp.Value;
                if (strategy == SplatRenderStrategy.GlobalSort)
                {
                    splatItem.count = splatItem.renderer.splatCount;
                    splatItem.offset = m_TotalSplatCount;
                    m_TotalSplatCount += splatItem.count;
                }
                m_ActiveSplats.Add(splatItem);
            }
            if (m_ActiveSplats.Count == 0)
                return false;

            if (strategy == SplatRenderStrategy.PerObject)
            {
                // sort them by order and depth from camera
                var camTr = cam.transform;
                m_ActiveSplats.Sort((a, b) =>
                {
                    var orderA = a.renderer.m_RenderOrder;
                    var orderB = b.renderer.m_RenderOrder;
                    if (orderA != orderB)
                        return orderB.CompareTo(orderA);
                    var trA = a.renderer.transform;
                    var trB = b.renderer.transform;
                    var posA = camTr.InverseTransformPoint(trA.position);
                    var posB = camTr.InverseTransformPoint(trB.position);
                    return posA.z.CompareTo(posB.z);
                });
            }
            return true;
        }

        private (float, float) SetupSortKeys(Camera cam, int bits)
        {
            if (bits == 32 || bits == 0)
                return (0.0f, 0.0f);


            Matrix4x4 worldToCamera = cam.worldToCameraMatrix;
            worldToCamera.m20 *= -1;
            worldToCamera.m21 *= -1;
            worldToCamera.m22 *= -1;

            float zMin = float.MaxValue, zMax = float.MinValue;
            foreach (var kvp in m_ActiveSplats)
            {
                var gs = kvp.renderer;
                Vector3 maxB = gs.asset.boundsMax, minB = gs.asset.boundsMin;
                Matrix4x4 mv = worldToCamera * gs.transform.localToWorldMatrix;
                for (int c = 0; c < 8; c++)
                {
                    var p = new Vector3((c & 1) != 0 ? maxB.x : minB.x,
                                        (c & 2) != 0 ? maxB.y : minB.y,
                                        (c & 4) != 0 ? maxB.z : minB.z);
                    float z = mv.MultiplyPoint3x4(p).z;
                    zMin = Mathf.Min(zMin, z);
                    zMax = Mathf.Max(zMax, z);
                }
            }
            float scale = ((1u << bits) - 1u) / Mathf.Max(zMax - zMin, 1e-4f);

            return (scale, -zMin);
        }

        // ReSharper disable once MemberCanBePrivate.Global - used by HDRP/URP features that are not always compiled
        public Material SortAndRenderSplats(Camera cam, CommandBuffer cmb)
        {
            var strategy = m_GlobalSettings != null ?
                            m_GlobalSettings.m_RenderStrategy
                            : GaussianSplatGlobalSettings.SplatRenderStrategy.PerObject;
            Material matComposite = null;
            switch (strategy)
            {
                case GaussianSplatGlobalSettings.SplatRenderStrategy.PerObject:
                    matComposite = SortAndRenderSplats_PerObject(cam, cmb);
                    break;
                case GaussianSplatGlobalSettings.SplatRenderStrategy.GlobalSort:
                    matComposite = SortAndRenderSplats_Global(cam, cmb);
                    break;
            }
            return matComposite;
        }

        private Material SortAndRenderSplats_PerObject(Camera cam, CommandBuffer cmb)
        {
            Material matComposite = null;
            SortMode requestedSortMode = m_GlobalSettings != null ? m_GlobalSettings.m_SortMode : SortMode.Radix;
            bool frustumCullingEnabled = m_GlobalSettings != null && m_GlobalSettings.m_EnableFrustumCulling;

            m_GlobalRenderer.InvalidateCullData();

            foreach (var kvp in m_ActiveSplats)
            {
                var gs = kvp.renderer;
                gs.EnsureSorterAndRegister(requestedSortMode);
                gs.EnsureMaterials();
                matComposite = gs.m_MatComposite;
                var mpb = kvp.mpb;

                // sort
                var matrix = gs.transform.localToWorldMatrix;

                bool useCulling = gs.CanUsePerObjectFrustumCulling(frustumCullingEnabled);
                bool leavingCulling = !useCulling && gs.HasValidCullData;
                bool regularSortFrame = gs.m_FrameCounter % gs.m_SortNthFrame == 0;
                bool refreshCulling = useCulling && (regularSortFrame || !gs.HasValidCullData);

                if (useCulling)
                {
                    if (refreshCulling)
                    {
                        gs.DispatchFrustumCulling(cmb, matrix, cam);
                        gs.CalcDistancesVisible(cmb, cam, matrix);
                        gs.SortPointsVisibleLocal(cmb);
                    }
                }
                else
                {
                    if (leavingCulling)
                        gs.ResetLocalSortKeys(cmb);

                    gs.InvalidateCullData();

                    if (regularSortFrame || leavingCulling)
                    {
                        gs.CalcDistancesLocal(cmb, cam, matrix);
                        gs.SortPointsLocal(cmb);
                    }
                }

                ++gs.m_FrameCounter;

                // cache view
                kvp.mpb.Clear();
                Material displayMat = gs.m_RenderMode switch
                {
                    GaussianSplatRenderer.RenderMode.DebugPoints => gs.m_MatDebugPoints,
                    GaussianSplatRenderer.RenderMode.DebugPointIndices => gs.m_MatDebugPoints,
                    GaussianSplatRenderer.RenderMode.DebugBoxes => gs.m_MatDebugBoxes,
                    GaussianSplatRenderer.RenderMode.DebugChunkBounds => gs.m_MatDebugBoxes,
                    _ => gs.m_MatSplats
                };
                if (displayMat == null)
                    continue;

                gs.SetAssetDataOnMaterial(mpb);
                mpb.SetBuffer(GaussianSplatRenderer.Props.SplatChunks, gs.m_GpuChunks);

                mpb.SetBuffer(GaussianSplatRenderer.Props.SplatViewData, gs.m_GpuView);

                mpb.SetBuffer(GaussianSplatRenderer.Props.OrderBuffer, gs.m_GpuSortKeys);
                mpb.SetFloat(GaussianSplatRenderer.Props.SplatScale, gs.m_SplatScale);
                mpb.SetFloat(GaussianSplatRenderer.Props.SplatOpacityScale, gs.m_OpacityScale);
                mpb.SetFloat(GaussianSplatRenderer.Props.SplatSize, gs.m_PointDisplaySize);
                mpb.SetInteger(GaussianSplatRenderer.Props.SHOrder, gs.m_SHOrder);
                mpb.SetInteger(GaussianSplatRenderer.Props.SHOnly, gs.m_SHOnly ? 1 : 0);
                mpb.SetInteger(GaussianSplatRenderer.Props.DisplayIndex, gs.m_RenderMode == GaussianSplatRenderer.RenderMode.DebugPointIndices ? 1 : 0);
                mpb.SetInteger(GaussianSplatRenderer.Props.DisplayChunks, gs.m_RenderMode == GaussianSplatRenderer.RenderMode.DebugChunkBounds ? 1 : 0);

                cmb.BeginSample(s_ProfCalcView);
                if (useCulling)
                    gs.CalcViewDataVisible(cmb, cam);
                else
                    gs.CalcViewDataLocal(cmb, cam);
                cmb.EndSample(s_ProfCalcView);

                // draw
                int indexCount = 6;
                int instanceCount = gs.splatCount;
                MeshTopology topology = MeshTopology.Triangles;
                if (gs.m_RenderMode is GaussianSplatRenderer.RenderMode.DebugBoxes or GaussianSplatRenderer.RenderMode.DebugChunkBounds)
                    indexCount = 36;
                if (gs.m_RenderMode == GaussianSplatRenderer.RenderMode.DebugChunkBounds)
                    instanceCount = gs.m_GpuChunksValid ? gs.m_GpuChunks.count : 0;

                cmb.BeginSample(s_ProfDraw);

                if (useCulling)
                    cmb.DrawProceduralIndirect(gs.m_GpuIndexBuffer, matrix, displayMat, 0, MeshTopology.Triangles, gs.drawArgsQuad, 0, mpb);
                else
                    cmb.DrawProcedural(gs.m_GpuIndexBuffer, matrix, displayMat, 0, topology, indexCount, instanceCount, mpb);

                cmb.EndSample(s_ProfDraw);
            }
            return matComposite;
        }

        private Material SortAndRenderSplats_Global(Camera cam, CommandBuffer cmb)
        {
            if (m_ActiveSplats.Count == 0 || m_TotalSplatCount <= 0)
                return null;

            if (!m_GlobalSettings.EnsureMaterials())
                return null;

            Material displayMat = m_GlobalSettings.GlobalSplatsMaterial;
            Material matComposite = m_GlobalSettings.GlobalCompositeMaterial;
            SortMode requestedSortMode = m_GlobalSettings.m_SortMode;
            SortMode resolvedSortMode = GaussianSplatPlatform.ResolveSortMode(requestedSortMode);
            ComputeShader splatUtilities = resolvedSortMode == SortMode.Radix
                                            ? m_GlobalSettings.CSSplatUtilitiesRadix
                                            : m_GlobalSettings.CSSplatUtilitiesFFX;

            bool useCulling = m_GlobalSettings.m_EnableFrustumCulling;
            bool stableCulling = m_GlobalSettings.m_StableCulling && resolvedSortMode == SortMode.FFX;

            int sortKeysBits = resolvedSortMode == SortMode.FFX ? (int)m_GlobalSettings.m_FFXSortKeyPrecision : 32;
            bool recreatedGlobalBuffers = m_GlobalRenderer.EnsureCapacity(m_TotalSplatCount, sortKeysBits, m_GlobalSettings.m_StableCulling, resolvedSortMode, splatUtilities);
            bool localCullDataValid = true;

            foreach (var kvp in m_ActiveSplats)
            {
                GaussianSplatRenderer gs = kvp.renderer;
                gs.EnsureSorterAndRegister(requestedSortMode);
                gs.EnsureMaterials();
                localCullDataValid &= gs.HasValidCullData;
            }

            var (sortKeysScale, sortKeysOffset) = SetupSortKeys(cam, sortKeysBits);
            m_GlobalRenderer.SetupSortKeys(cmb, sortKeysBits, sortKeysScale, sortKeysOffset);

            bool regularSortFrame = m_GlobalRenderer.m_FrameCounter % m_GlobalSettings.m_GlobalSortNthFrame == 0;
            bool leavingCulling = !useCulling && m_GlobalRenderer.HasValidCullData;
            bool refreshCulling = useCulling &&
                (recreatedGlobalBuffers || regularSortFrame || !m_GlobalRenderer.HasValidCullData || !localCullDataValid);
            bool refreshFullSort = !useCulling && (recreatedGlobalBuffers || regularSortFrame || leavingCulling);

            if (refreshCulling)
                m_GlobalRenderer.BeginCulling(cmb);
            else if (refreshFullSort)
                m_GlobalRenderer.InitSortKeys(cmb);

            foreach (var kvp in m_ActiveSplats)
            {
                GaussianSplatRenderer gs = kvp.renderer;
                Matrix4x4 matrix = gs.transform.localToWorldMatrix;

                if (refreshCulling)
                {
                    if (stableCulling)
                    {
                        gs.CalcDistancesVisibleGlobalStable(cmb, cam, matrix, m_GlobalRenderer.sortDistances,
                            m_GlobalRenderer.sortkeys, m_GlobalRenderer.visibleCount, kvp.offset,
                            m_GlobalRenderer.VisibleMask, m_GlobalRenderer.GroupCounts, m_GlobalRenderer.GroupOffsets);
                    }
                    else
                    {
                        gs.DispatchFrustumCulling(cmb, matrix, cam);
                        gs.CalcDistancesVisibleGlobal(cmb, cam, matrix, m_GlobalRenderer.sortDistances,
                            m_GlobalRenderer.sortkeys, m_GlobalRenderer.visibleCount, kvp.offset);
                    }
                }
                else if (refreshFullSort)
                {
                    gs.CalcDistancesGlobal(cmb, cam, matrix, m_GlobalRenderer.sortDistances, kvp.offset, true);
                }

                if (!useCulling)
                    gs.InvalidateCullData();

                cmb.BeginSample(s_ProfCalcView);
                if (useCulling)
                    gs.CalcViewDataVisibleGlobal(cmb, cam, m_GlobalRenderer.viewData, kvp.offset);
                else
                    gs.CalcViewDataGlobal(cmb, cam, m_GlobalRenderer.viewData, kvp.offset);
                cmb.EndSample(s_ProfCalcView);
            }

            if (refreshCulling)
                m_GlobalRenderer.FinishCulling(cmb);
            else if (refreshFullSort)
                m_GlobalRenderer.SortPointsGlobal(cmb);

            if (!useCulling)
                m_GlobalRenderer.InvalidateCullData();

            ++m_GlobalRenderer.m_FrameCounter;

            MaterialPropertyBlock mpb = m_GlobalRenderer.mpb;
            mpb.Clear();
            mpb.SetBuffer(GaussianSplatRenderer.Props.SplatViewData, m_GlobalRenderer.viewData);
            mpb.SetBuffer(GaussianSplatRenderer.Props.OrderBuffer, m_GlobalRenderer.sortkeys);
            mpb.SetInteger(GaussianSplatRenderer.Props.SplatCount, m_TotalSplatCount);

            //Set the blending mode for the precision optimization
            bool frontToBack = m_GlobalSettings.m_RenderTargetPrecision == RenderTargetPrecision.Original16Bit;
            displayMat.SetFloat(GaussianSplatRenderer.Props.GlobalShaderSrcBlend, frontToBack ? 8 : 1);
            displayMat.SetFloat(GaussianSplatRenderer.Props.GlobalShaderDstBlend, frontToBack ? 1 : 10);
            // Supply arguments for the precision optimization
            mpb.SetInteger(GaussianSplatRenderer.Props.GlobalShaderSplatsBackToFront, frontToBack ? 0 : 1);
            mpb.SetInteger(GaussianSplatRenderer.Props.SplatCount, useCulling ? 0 : m_TotalSplatCount);
            mpb.SetBuffer(GaussianSplatRenderer.Props.ArgsDispatchVisible, m_GlobalRenderer.drawArgs);
            mpb.SetFloat("_SplatColorScale", frontToBack ? 1 : SplatColorScaleLowPrecision);
            matComposite.SetFloat("_SplatColorScale", frontToBack ? 1 : SplatColorScaleLowPrecision);

            cmb.BeginSample(s_ProfDraw);
            if (useCulling)
                cmb.DrawProceduralIndirect(m_GlobalRenderer.indexBuffer, Matrix4x4.identity, displayMat, 0,
                    MeshTopology.Triangles, m_GlobalRenderer.drawArgs, 0, mpb);
            else
                cmb.DrawProcedural(m_GlobalRenderer.indexBuffer, Matrix4x4.identity, displayMat, 0,
                    MeshTopology.Triangles, 6, m_TotalSplatCount, mpb);
            cmb.EndSample(s_ProfDraw);

            return matComposite;
        }

        // ReSharper disable once MemberCanBePrivate.Global - used by HDRP/URP features that are not always compiled
        // ReSharper disable once UnusedMethodReturnValue.Global - used by HDRP/URP features that are not always compiled
        public CommandBuffer InitialClearCmdBuffer(Camera cam)
        {
            m_CommandBuffer ??= new CommandBuffer { name = "RenderGaussianSplats" };
            if (GraphicsSettings.currentRenderPipeline == null && cam != null && !m_CameraCommandBuffersDone.Contains(cam))
            {
                cam.AddCommandBuffer(CameraEvent.AfterForwardAlpha, m_CommandBuffer);
                m_CameraCommandBuffersDone.Add(cam);
            }

            // get render target for all splats
            m_CommandBuffer.Clear();
            return m_CommandBuffer;
        }

        void OnPreCullCamera(Camera cam)
        {
            if (!GatherSplatsForCamera(cam))
                return;

            InitialClearCmdBuffer(cam);

            // effective precision: low-precision modes only exist in the GlobalSort draw path
            var precision = RenderTargetPrecision.Original16Bit;
            if (m_GlobalSettings != null &&
                m_GlobalSettings.m_RenderStrategy == SplatRenderStrategy.GlobalSort)
                precision = m_GlobalSettings.m_RenderTargetPrecision;

            // 10-bit needs the composite material for the prefill; without it, fall back to 8-bit
            bool balancedRT = precision == RenderTargetPrecision.Balanced10Bit && m_GlobalSettings.EnsureMaterials();
            if (precision == RenderTargetPrecision.Balanced10Bit && !balancedRT)
                precision = RenderTargetPrecision.Fastest8Bit;

            bool msaaTarget = cam.targetTexture != null
                ? cam.targetTexture.antiAliasing > 1
                : cam.allowMSAA && QualitySettings.antiAliasing > 1;
            bool needsSceneCopy = balancedRT && (msaaTarget || (cam.targetTexture == null && !cam.allowHDR));

            GraphicsFormat renderTargetFormat = precision  switch{
                RenderTargetPrecision.Fastest8Bit   => GraphicsFormat.R8G8B8A8_UNorm,
                RenderTargetPrecision.Balanced10Bit => GraphicsFormat.A2B10G10R10_UNormPack32,
                _                                   => GraphicsFormat.R16G16B16A16_SFloat
            };

            m_CommandBuffer.SetGlobalTexture(GaussianSplatRenderer.Props.CameraTargetTexture, BuiltinRenderTextureType.CameraTarget);

            if(needsSceneCopy)
            {
                // 1. copy the current camera image (works for screen, HDR buffer and MSAA)
                m_CommandBuffer.GetTemporaryRT(GaussianSplatRenderer.Props.GlobalShaderBackgroundCopy, -1, -1, 0, FilterMode.Point, GraphicsFormat.R16G16B16A16_SFloat);
                m_CommandBuffer.Blit(BuiltinRenderTextureType.CurrentActive, GaussianSplatRenderer.Props.GlobalShaderBackgroundCopy);
                // 2. Blit switched the active target to the copy: switch back so the next line picks up the camera's depth again
                m_CommandBuffer.SetRenderTarget(BuiltinRenderTextureType.CameraTarget);
            } else if (balancedRT){
                m_CommandBuffer.SetGlobalTexture(GaussianSplatRenderer.Props.GlobalShaderBackgroundCopy, BuiltinRenderTextureType.CameraTarget);
            }

            m_CommandBuffer.GetTemporaryRT(GaussianSplatRenderer.Props.GaussianSplatRT, -1, -1, 0, FilterMode.Point, renderTargetFormat);
            m_CommandBuffer.SetRenderTarget(GaussianSplatRenderer.Props.GaussianSplatRT, BuiltinRenderTextureType.CurrentActive);

            if (balancedRT)
                m_CommandBuffer.DrawProcedural(Matrix4x4.identity, m_GlobalSettings.GlobalCompositeMaterial, 2, MeshTopology.Triangles, 3, 1);
            else
                m_CommandBuffer.ClearRenderTarget(RTClearFlags.Color, new Color(0,0,0,0), 0, 0);

            // add sorting, view calc and drawing commands for each splat object
            Material matComposite = SortAndRenderSplats(cam, m_CommandBuffer);
            if (matComposite == null)
            {
                m_CommandBuffer.ReleaseTemporaryRT(GaussianSplatRenderer.Props.GaussianSplatRT);
                if (needsSceneCopy)
                    m_CommandBuffer.ReleaseTemporaryRT(GaussianSplatRenderer.Props.GlobalShaderBackgroundCopy);
                return;
            }

            // compose
            m_CommandBuffer.BeginSample(s_ProfCompose);
            m_CommandBuffer.SetRenderTarget(BuiltinRenderTextureType.CameraTarget);
            m_CommandBuffer.DrawProcedural(Matrix4x4.identity, matComposite, balancedRT ? 1 : 0, MeshTopology.Triangles, 3, 1);
            m_CommandBuffer.EndSample(s_ProfCompose);

            m_CommandBuffer.ReleaseTemporaryRT(GaussianSplatRenderer.Props.GaussianSplatRT);
            if (needsSceneCopy)
                m_CommandBuffer.ReleaseTemporaryRT(GaussianSplatRenderer.Props.GlobalShaderBackgroundCopy);
        }
    }
}
