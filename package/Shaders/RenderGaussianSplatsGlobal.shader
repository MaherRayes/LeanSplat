// SPDX-License-Identifier: MIT
Shader "Gaussian Splatting/Render Splats Global"
{
	Properties
	{
		_SrcBlend("Src Blend", Float) = 8	// 8 is OneMinusDstAlpha used by 16-Bit mode
		_DstBlend("Dst Blend", Float) = 1	// 1 is One
	}
    SubShader
    {
        Tags { "RenderType"="Transparent" "Queue"="Transparent" }

        Pass
        {
            ZWrite Off
            Blend [_SrcBlend] [_DstBlend]
            Cull Off
            
CGPROGRAM
#pragma vertex vert
#pragma fragment frag
#pragma require compute
#pragma use_dxc

#include "GaussianSplatting.hlsl"

StructuredBuffer<uint> _OrderBuffer;

struct v2f
{
    half4 col : COLOR0;
    float2 pos : TEXCOORD0;
    float4 vertex : SV_POSITION;
};

StructuredBuffer<SplatViewData> _SplatViewData;

uint _SplatsBackToFront;					// 0 = Front to back, 1 = Back to front
//Args needed for drawing back to front
uint _SplatCount;						// 0 = need to read from _ArgsDispatchVisible because of frustum culling, Otherwise use it.
ByteAddressBuffer _ArgsDispatchVisible;	// Needed for the number of splats after frustum culling
float _SplatColorScale; 				// For brightness correction


v2f vert (uint vtxID : SV_VertexID, uint instID : SV_InstanceID)
{
    v2f o = (v2f)0;

    if (_SplatsBackToFront){
		uint drawCount = _SplatCount != 0 ? _SplatCount : _ArgsDispatchVisible.Load(4);
		instID = drawCount - 1 - instID;
	}

	instID = _OrderBuffer[instID];
	
	SplatViewData view = _SplatViewData[instID];
	float4 centerClipPos = view.pos;
	bool behindCam = centerClipPos.w <= 0;
	if (behindCam)
	{
		o.vertex = asfloat(0x7fc00000); // NaN discards the primitive
	}
	else
	{
		o.col.r = f16tof32(view.color.x >> 16);
		o.col.g = f16tof32(view.color.x);
		o.col.b = f16tof32(view.color.y >> 16);
		o.col.a = f16tof32(view.color.y);

		uint idx = vtxID;
		float2 quadPos = float2(idx&1, (idx>>1)&1) * 2.0 - 1.0;
		quadPos *= 2;

		o.pos = quadPos;

		float2 deltaScreenPos = (quadPos.x * view.axis1 + quadPos.y * view.axis2) * 2 / _ScreenParams.xy;
		o.vertex = centerClipPos;
		o.vertex.xy += deltaScreenPos * centerClipPos.w;

	}
	FlipProjectionIfBackbuffer(o.vertex);
    return o;
}

half4 frag (v2f i) : SV_Target
{
	float power = -dot(i.pos, i.pos);
	half alpha = exp(power);
	if (i.col.a >= 0)
	{
		alpha = saturate(alpha * i.col.a);
	}
	else
	{
		// "selected" splat: magenta outline, increase opacity, magenta tint
		half3 selectedColor = half3(1,0,1);
		if (alpha > 7.0/255.0)
		{
			if (alpha < 10.0/255.0)
			{
				alpha = 1;
				i.col.rgb = selectedColor;
			}
			alpha = saturate(alpha + 0.3);
		}
		i.col.rgb = lerp(i.col.rgb, selectedColor, 0.5);
	}
	
    if (alpha < 1.0/255.0)
        discard;

	i.col.rgb = i.col.rgb * _SplatColorScale;
    half4 res = half4(i.col.rgb * alpha, alpha);
	
    return res;
}
ENDCG
        }
    }
}
