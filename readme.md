# Unity Gaussian Splatting – Global Sorting, FFX and Frustum Culling

This repository is an extended version of [Aras Pranckevičius' UnityGaussianSplatting plugin](https://github.com/aras-p/UnityGaussianSplatting).

It adds global rendering for multiple Gaussian splats, an FFX sorting option, WebGPU support and GPU frustum culling.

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

### Global Settings

The `GaussianSplatGlobalSettings` component provides scene-wide control over features including:

- Per-object or global rendering
- Radix or FFX sorting
- Frustum culling
- Global sorting frequency
- Global rendering resources

## Compatibility

- Switched to Unity 6 but Unity 2022 is supported for native builds (Requires manually adding the package).
- WebGPU requires Unity 6 and the FFX sorter.
- The original Radix sorter remains available on supported graphics APIs.

## Acknowledgements

- [Aras Pranckevičius](https://github.com/aras-p) for creating the original [UnityGaussianSplatting](https://github.com/aras-p/UnityGaussianSplatting) plugin.
- [Brendan Duncan](https://github.com/brendan-duncan) for his [FFX sorter integration](https://github.com/brendan-duncan/UnityGaussianSplatting), which was used as the basis for the FFX implementation in this project.
- [AMD FidelityFX Parallel Sort](https://github.com/GPUOpen-Effects/FidelityFX-ParallelSort) for the underlying sorting algorithm.

## License

This project retains the original MIT license. See [LICENSE.md](LICENSE.md) for details.