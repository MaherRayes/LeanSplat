# Unity Gaussian Splatting – Global Sorting, FFX, Frustum Culling and WebGPU Optimizations

This repository is an extended version of [Aras Pranckevičius' UnityGaussianSplatting plugin](https://github.com/aras-p/UnityGaussianSplatting).

It adds global rendering for multiple Gaussian splats, an FFX sorting option, WebGPU support, GPU frustum culling and a set of optimizations aimed at weaker GPUs and web builds.

## Added Features

### Global Rendering Mode

All active Gaussian splats can be combined into one globally sorted render pass. This provides correct sorting and blending when multiple splat objects overlap in the same scene.

### FidelityFX Sorter and WebGPU

An alternative sorter based on AMD FidelityFX Parallel Sort is included alongside the original Radix sorter.

The FFX sorter does not rely on GPU wave operations, allowing WebGPU builds with Unity 6. It is slower than the original Radix sorter, and WebGPU exports introduce an additional performance penalty.

For native builds, use the Radix sorter when supported and performance is the priority.

### Frustum Culling

GPU frustum culling removes splats outside the camera view before sorting and rendering.

In a tested room scene, this produced approximately a **30–70% performance improvement**, depending on the camera position and how much of the scene was visible. Larger scenes may benefit even more.

Performance gains will vary depending on the scene, hardware and camera coverage.

### Optimizations

The following options trade a small amount of accuracy for speed. All of them are set per scene in `GaussianSplatGlobalSettings`, and the defaults keep the original behaviour.

- **Splat render target precision** (Global mode) – renders splats into a 16-bit (original), 10-bit or 8-bit target. Lower precision reduces blending cost, which matters most at high resolutions. The low-precision modes draw splats back to front.
  - *10-bit:* close to the original look; where the background shows through the splats, it is blended slightly differently.
  - *8-bit:* fastest, but can show banding and slight tinting on large bright surfaces.
- **Sort key precision** (FFX only) – sorts 24-bit or 16-bit depth keys instead of 32-bit floats, which removes 2 or 4 of the 8 sort passes. Keys cover only the depth range of the visible scene. Very close splats can share a key, so combine this with stable culling.
- **Stable culling order** (Global mode, FFX only) – frustum culling writes the visible splats in a fixed order instead of a random one, so splats with equal sort keys no longer swap places every frame (popping). Costs a little extra culling time.

In testing on a laptop with weak integrated Intel GPU (Intel® Core™ Ultra 5 235U) targeting WebGPU build, these optimizations together raised frame rates by roughly **1.3–1.8×**, depending on asset quality and resolution.

### World-Space UI with Splats

The `UI_ZWrite` shader and material (`UI/Default_ZWrite`) are a version of Unity's default UI shader that writes depth. Assign the material to world-space UI elements so the splats are correctly hidden behind them.

### Global Settings

The `GaussianSplatGlobalSettings` component provides scene-wide control over features including:

- Per-object or global rendering
- Radix or FFX sorting
- Frustum culling
- Global sorting frequency
- Splat render target precision
- Sort key precision
- Stable culling order
- Global rendering resources

## Compatibility

- Requires Unity 6.4 or newer. The code uses `EntityId`, which does not exist in Unity 2022.
- WebGPU requires the FFX sorter.
- The original Radix sorter remains available on supported graphics APIs (Direct3D 12, Vulkan).

## Acknowledgements

- [Aras Pranckevičius](https://github.com/aras-p) for creating the original [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) plugin.
- [Brendan Duncan](https://github.com/brendan-duncan) for his [FFX sorter integration](https://github.com/brendan-duncan/UnityGaussianSplatting), which was used as the basis for the FFX implementation in this project.
- [AMD FidelityFX Parallel Sort](https://github.com/GPUOpen-Effects/FidelityFX-ParallelSort) for the underlying sorting algorithm.

## License

This project retains the original MIT license. See [LICENSE.md](LICENSE.md) for details.
