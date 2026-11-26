// SPDX-License-Identifier: MIT
Shader "Hidden/Gaussian Splatting/Composite"
{

    CGINCLUDE
    #include "UnityCG.cginc"

    struct v2f
    {
        float4 vertex : SV_POSITION;
    };

    v2f vert (uint vtxID : SV_VertexID)
    {
        v2f o;
        float2 quadPos = float2(vtxID&1, (vtxID>>1)&1) * 4.0 - 1.0;
        o.vertex = float4(quadPos, 1, 1);
        return o;
    }

    Texture2D _GaussianSplatRT;
    Texture2D _SplatBackgroundCopy;

    float _SplatColorScale;     //Needed for the brightness correction in case of low precision RT
    float SplatColorScale() { return _SplatColorScale > 0 ? _SplatColorScale : 1; }

    ENDCG

    SubShader
    {
        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            half4 frag (v2f i) : SV_Target
            {
                half4 col = _GaussianSplatRT.Load(int3(i.vertex.xy, 0));

                if(col.a <= 0.0)
                    return float4(0.0, 0.0, 0.0, 0.0);

                float3 rgb = col.rgb / max(col.a, 1e-6);
                rgb = rgb / SplatColorScale();

                return float4(GammaToLinearSpace(rgb), col.a);
            }
            ENDCG
        }

        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend Off

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            half4 frag (v2f i) : SV_Target
            {
                half4 col = _GaussianSplatRT.Load(int3(i.vertex.xy, 0));
                col.rgb = col.rgb / SplatColorScale();
                return float4(GammaToLinearSpace(col.rgb), 1.0);
            }
            ENDCG
        }

        Pass
        {
            ZWrite Off
            ZTest Always
            Cull Off
            Blend Off

            CGPROGRAM
            #pragma vertex vert
            #pragma fragment frag
            #pragma require compute
            #pragma use_dxc

            half4 frag (v2f i) : SV_Target
            {
                half4 val = _SplatBackgroundCopy.Load(int3(i.vertex.xy, 0));
                val.rgb = max(val.rgb, 0.0);
                return float4(LinearToGammaSpace(val.rgb) * SplatColorScale(), 0.0);
            }

            ENDCG


        }
    }
}
