// SPDX-License-Identifier: MIT

using GaussianSplatting.Runtime;
using UnityEditor;
using UnityEngine;

namespace GaussianSplatting.Editor
{
    [CustomEditor(typeof(GaussianSplatGlobalSettings))]
    public class GaussianSplatGlobalSettingsEditor : UnityEditor.Editor
    {
        SerializedProperty m_PropRenderStrategy;
        SerializedProperty m_PropGlobalSortNthFrame;
        SerializedProperty m_PropSortMode;
        SerializedProperty m_PropEnableFrustumCulling;
        SerializedProperty m_PropRenderTargetPrecision;
        SerializedProperty m_PropFFXSortKeyPrecision;
        SerializedProperty m_PropStableCulling;
        SerializedProperty m_PropShaderSplats;
        SerializedProperty m_PropShaderComposite;
        SerializedProperty m_PropCSSplatUtilitiesRadix;
        SerializedProperty m_PropCSSplatUtilitiesFFX;

        bool m_ResourcesExpanded = true;

        void OnEnable()
        {
            m_PropRenderStrategy = serializedObject.FindProperty("m_RenderStrategy");
            m_PropGlobalSortNthFrame = serializedObject.FindProperty("m_GlobalSortNthFrame");
            m_PropSortMode = serializedObject.FindProperty("m_SortMode");
            m_PropEnableFrustumCulling = serializedObject.FindProperty("m_EnableFrustumCulling");
            m_PropRenderTargetPrecision = serializedObject.FindProperty("m_RenderTargetPrecision");
            m_PropFFXSortKeyPrecision = serializedObject.FindProperty("m_FFXSortKeyPrecision");
            m_PropStableCulling = serializedObject.FindProperty("m_StableCulling");
            m_PropShaderSplats = serializedObject.FindProperty("m_GlobalSplatsShader");
            m_PropShaderComposite = serializedObject.FindProperty("m_GlobalCompositeShader");
            m_PropCSSplatUtilitiesRadix = serializedObject.FindProperty("m_CSSplatUtilitiesRadix");
            m_PropCSSplatUtilitiesFFX = serializedObject.FindProperty("m_CSSplatUtilitiesFFX");
        }

        public override void OnInspectorGUI()
        {
            serializedObject.Update();

            GUILayout.Label("Global Render Strategy", EditorStyles.boldLabel);
            EditorGUILayout.PropertyField(m_PropRenderStrategy);

            bool globalSort = m_PropRenderStrategy.enumValueIndex ==
                (int)GaussianSplatGlobalSettings.SplatRenderStrategy.GlobalSort;
            bool radixSort = m_PropSortMode.enumValueIndex ==
                (int)GaussianSplatGlobalSettings.SortMode.Radix;

            using (new EditorGUI.DisabledScope(!globalSort))
            {
                EditorGUILayout.PropertyField(m_PropGlobalSortNthFrame);
            }

            if (globalSort)
            {
                EditorGUILayout.HelpBox(
                    "Global sort mode renders all splats in one globally sorted splat pass. Debug render modes remain per-object only.",
                    MessageType.Info
                );
            }

            EditorGUI.BeginChangeCheck();           
            EditorGUILayout.PropertyField(m_PropSortMode);
            if (EditorGUI.EndChangeCheck())
            {
                serializedObject.ApplyModifiedProperties();

                foreach (var obj in targets)
                {
                    if (obj is GaussianSplatRenderer renderer && renderer.enabled)
                    {
                        renderer.Reset();
                        EditorUtility.SetDirty(renderer);
                    }

                    if(obj is GaussianSplatGlobalSettings globalSettings)
                    {
                        globalSettings.ResetGlobalSorter();
                        EditorUtility.SetDirty(globalSettings);
                    }
                }

                return;
            }

            EditorGUILayout.PropertyField(m_PropEnableFrustumCulling);

            if (globalSort){
                EditorGUILayout.PropertyField(m_PropRenderTargetPrecision);
                if (m_PropRenderTargetPrecision.enumValueIndex == 
                (int)GaussianSplatGlobalSettings.RenderTargetPrecision.Balanced10Bit)
                {
                    EditorGUILayout.HelpBox(
                        "10-bit precision increases draw speed at the cost of less accurate colors and brightness blending with the background",
                        MessageType.Info
                    );
                } else if (m_PropRenderTargetPrecision.enumValueIndex ==
                (int)GaussianSplatGlobalSettings.RenderTargetPrecision.Fastest8Bit)
                {
                    EditorGUILayout.HelpBox(
                        "8-bit precision increases draw speed at the cost of less accurate colors, dirty effect, and brightness clamping",
                        MessageType.Info
                    );
                }

                if (!radixSort)
                {
                    EditorGUILayout.PropertyField(m_PropFFXSortKeyPrecision);

                    if (m_PropFFXSortKeyPrecision.enumValueIndex != 2)
                    {
                        EditorGUILayout.HelpBox(
                            "This option improves the performance for sorter bound scenarios. However, it could produce artifacts in very large scenes or unevenly splat distribution in a scene",
                            MessageType.Info
                        );
                    }

                    EditorGUILayout.PropertyField(m_PropStableCulling);

                    if (m_PropStableCulling.boolValue)
                    {
                        EditorGUILayout.HelpBox(
                            "Stable culling fixes sorting artifacts between very close splats (popping artifacts) at a small cost of performance",
                            MessageType.Info
                        );
                    }
                }
            }

            EditorGUILayout.Space();

            m_ResourcesExpanded = EditorGUILayout.Foldout(
                m_ResourcesExpanded,
                "Resources",
                true,
                EditorStyles.foldoutHeader
            );

            if (m_ResourcesExpanded)
            {
                EditorGUILayout.PropertyField(m_PropShaderSplats);
                EditorGUILayout.PropertyField(m_PropShaderComposite);
                EditorGUILayout.PropertyField(m_PropCSSplatUtilitiesRadix);
                EditorGUILayout.PropertyField(m_PropCSSplatUtilitiesFFX);
            }

            if (globalSort && HasMissingResources())
            {
                EditorGUILayout.HelpBox(
                    "Global sort resources are not fully assigned.",
                    MessageType.Error
                );
            }

            serializedObject.ApplyModifiedProperties();
        }

        bool HasMissingResources()
        {
            return m_PropShaderSplats.objectReferenceValue == null ||
                   m_PropShaderComposite.objectReferenceValue == null ||
                   m_PropCSSplatUtilitiesRadix.objectReferenceValue == null ||
                   m_PropCSSplatUtilitiesFFX.objectReferenceValue == null;
        }
    }
}