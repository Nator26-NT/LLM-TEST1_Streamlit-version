import streamlit as st
import numpy as np
import trimesh
import trimesh.transformations as tf
from trimesh import creation, boolean
from trimesh.exchange.gltf import export_glb
import base64
from PIL import Image
import io

# ----------------------------------------------------------------------
# Load AI models (cached to avoid reloading)
# ----------------------------------------------------------------------
@st.cache_resource
def load_classifier():
    """Load zero-shot classification pipeline."""
    try:
        from transformers import pipeline
        return pipeline(
            "zero-shot-classification",
            model="typeform/distilbert-base-uncased-mnli",
            device=-1
        )
    except ImportError:
        st.warning("transformers not installed. Classification will fallback to keyword matching.")
        return None

@st.cache_resource
def load_summarizer():
    """Load T5 model and tokenizer."""
    try:
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tokenizer = AutoTokenizer.from_pretrained("t5-small")
        model = AutoModelForSeq2SeqLM.from_pretrained("t5-small")
        return model, tokenizer
    except ImportError:
        st.warning("transformers not installed. Summarization will fallback to default.")
        return None, None

classifier = load_classifier()
summarizer_model, summarizer_tokenizer = load_summarizer()

# ----------------------------------------------------------------------
# Helper functions (AI and 3D)
# ----------------------------------------------------------------------
def classify_object(description: str) -> str:
    """Determine object type using zero-shot or fallback."""
    if classifier is not None:
        candidate_labels = ["hard hat", "wrench", "safety cone", "safety glasses", "generic"]
        label_map = {
            "hard hat": "hard_hat",
            "wrench": "wrench",
            "safety cone": "safety_cone",
            "safety glasses": "safety_glasses",
            "generic": "generic"
        }
        try:
            result = classifier(description, candidate_labels)
            top_label = result['labels'][0]
            return label_map.get(top_label, "generic")
        except Exception as e:
            st.error(f"Classification failed: {e}")
    # Fallback: keyword matching
    desc_lower = description.lower()
    if "hard hat" in desc_lower or "helmet" in desc_lower:
        return "hard_hat"
    if "wrench" in desc_lower:
        return "wrench"
    if "cone" in desc_lower:
        return "safety_cone"
    if "glass" in desc_lower or "goggle" in desc_lower:
        return "safety_glasses"
    return "generic"

def generate_summary(description: str, obj_type: str) -> str:
    """Generate educational summary using T5 or fallback."""
    if summarizer_model is not None and summarizer_tokenizer is not None:
        prompt = f"summarize: This {obj_type.replace('_', ' ')} is used in industrial settings. {description}"
        try:
            inputs = summarizer_tokenizer.encode(prompt, return_tensors="pt", max_length=512, truncation=True)
            summary_ids = summarizer_model.generate(inputs, max_length=50, min_length=10, do_sample=False)
            summary = summarizer_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
            if summary:
                return summary
        except Exception as e:
            st.error(f"Summarization failed: {e}")
    # Fallback
    type_name = obj_type.replace('_', ' ')
    if obj_type == "hard_hat":
        return "A hard hat protects the head from falling objects and impact. It is essential on construction sites."
    elif obj_type == "wrench":
        return "A wrench is used to tighten or loosen nuts and bolts, commonly in mechanical and construction work."
    elif obj_type == "safety_cone":
        return "Safety cones mark hazardous areas and guide traffic. They are vital for worksite safety."
    elif obj_type == "safety_glasses":
        return "Safety glasses shield eyes from debris and chemicals. They are mandatory in many industrial environments."
    else:
        return f"This {type_name} is a generic tool used in industrial settings for various tasks."

# ----------------------------------------------------------------------
# 3D model creation functions
# ----------------------------------------------------------------------
def create_hard_hat():
    dome = creation.uv_sphere(radius=1.0, count=[32, 32])
    dome.apply_transform(tf.translation_matrix([0, 0, 0.5]))
    brim = creation.cylinder(radius=1.2, height=0.2, sections=32)
    brim.apply_transform(tf.translation_matrix([0, 0, 0.0]))
    hat = trimesh.util.concatenate([dome, brim])
    peak = creation.cylinder(radius=0.3, height=0.3, sections=16)
    peak.apply_transform(tf.translation_matrix([0, 0, 0.9]))
    hat = trimesh.util.concatenate([hat, peak])
    hat.visual.vertex_colors = [255, 200, 0, 255]
    return hat

def create_wrench():
    handle = creation.box(extents=[2.5, 0.6, 0.4])
    handle.apply_transform(tf.translation_matrix([0, 0, 0]))
    ring = creation.cylinder(radius=0.7, height=0.4, sections=32)
    ring.apply_transform(tf.translation_matrix([1.3, 0, 0]))
    ring2 = creation.cylinder(radius=0.5, height=0.41, sections=32)
    ring2.apply_transform(tf.translation_matrix([1.3, 0, 0]))
    ring_open = boolean.difference([ring, ring2])
    if ring_open is None:
        ring_open = ring
    wrench = trimesh.util.concatenate([handle, ring_open])
    wrench.visual.vertex_colors = [100, 100, 100, 255]
    return wrench

def create_safety_cone():
    cone = creation.cone(radius=0.8, height=1.5, sections=32)
    base = creation.cylinder(radius=0.9, height=0.1, sections=32)
    base.apply_transform(tf.translation_matrix([0, 0, -0.75]))
    cone.apply_transform(tf.translation_matrix([0, 0, -0.2]))
    full = trimesh.util.concatenate([cone, base])
    full.visual.vertex_colors = [255, 100, 0, 255]
    return full

def create_safety_glasses():
    lens = creation.cylinder(radius=0.4, height=0.1, sections=24)
    lens_left = lens.copy()
    lens_left.apply_transform(tf.translation_matrix([-0.5, 0, 0]))
    lens_right = lens.copy()
    lens_right.apply_transform(tf.translation_matrix([0.5, 0, 0]))
    bridge = creation.box(extents=[0.6, 0.15, 0.1])
    bridge.apply_transform(tf.translation_matrix([0, 0, 0]))
    glasses = trimesh.util.concatenate([lens_left, lens_right, bridge])
    glasses.visual.vertex_colors = [0, 150, 255, 255]
    return glasses

def create_generic():
    box = creation.box(extents=[1.0, 1.0, 1.0])
    box.visual.vertex_colors = [128, 128, 128, 255]
    return box

def generate_glb_bytes(obj_type: str) -> bytes:
    """Return GLB bytes for the given object type."""
    if obj_type == "hard_hat":
        mesh = create_hard_hat()
    elif obj_type == "wrench":
        mesh = create_wrench()
    elif obj_type == "safety_cone":
        mesh = create_safety_cone()
    elif obj_type == "safety_glasses":
        mesh = create_safety_glasses()
    else:
        mesh = create_generic()

    mesh.apply_translation(-mesh.centroid)
    scale_factor = 1.5 / max(mesh.extents)
    mesh.apply_scale(scale_factor)

    return export_glb(mesh)

# ----------------------------------------------------------------------
# Streamlit UI
# ----------------------------------------------------------------------
st.set_page_config(page_title="NexEra AI 3D Pipeline", layout="wide")
st.title("🔧 NexEra AI-Generated 3D Training Content")
st.markdown("Turn text or images into interactive 3D models with educational summaries.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("📝 Input")
    input_method = st.radio("Choose input type:", ["Text description", "Image upload"], index=0)

    description = ""
    if input_method == "Text description":
        description = st.text_area("Describe the object", placeholder="e.g., a yellow hard hat")
    else:
        uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
        if uploaded_file:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width=200)
            # For simplicity, we treat the filename as description.
            # In a full implementation, you could run an image captioning model.
            description = f"Image: {uploaded_file.name}"

    generate = st.button("Generate 3D Model", type="primary")

with col2:
    st.subheader("🎨 Output")

if generate and description:
    with st.spinner("🤖 Classifying object..."):
        obj_type = classify_object(description)
    with st.spinner("📖 Generating summary..."):
        summary = generate_summary(description, obj_type)
    with st.spinner("🔨 Creating 3D model..."):
        glb_bytes = generate_glb_bytes(obj_type)

    # Display summary
    with col2:
        st.success(f"**Detected:** {obj_type.replace('_', ' ').title()}")
        st.info(f"**Educational Summary:**\n{summary}")

        # Convert GLB bytes to base64 data URI
        b64 = base64.b64encode(glb_bytes).decode("utf-8")
        data_uri = f"data:model/gltf-binary;base64,{b64}"

        # Fixed viewer HTML with proper container and dynamic sizing
        viewer_html = f"""
        <div id="viewer-container" style="height: 500px; width: 100%; border-radius: 10px; overflow: hidden; position: relative;">
            <style>
                body {{ margin: 0; overflow: hidden; }}
                #info {{
                    position: absolute;
                    top: 20px;
                    left: 20px;
                    background: rgba(0,0,0,0.7);
                    color: white;
                    padding: 5px 10px;
                    font-family: sans-serif;
                    pointer-events: none;
                    z-index: 10;
                    border-radius: 4px;
                }}
            </style>
            <div id="info">🖱️ Drag to rotate | Right-click to pan | Scroll to zoom</div>
            <script type="importmap">
                {{
                    "imports": {{
                        "three": "https://unpkg.com/three@0.128.0/build/three.module.js",
                        "three/addons/": "https://unpkg.com/three@0.128.0/examples/jsm/"
                    }}
                }}
            </script>
            <script type="module">
                import * as THREE from 'three';
                import {{ OrbitControls }} from 'three/addons/controls/OrbitControls.js';
                import {{ GLTFLoader }} from 'three/addons/loaders/GLTFLoader.js';

                const container = document.getElementById('viewer-container');
                const scene = new THREE.Scene();
                scene.background = new THREE.Color(0x111122);
                const camera = new THREE.PerspectiveCamera(45, container.clientWidth / container.clientHeight, 0.1, 1000);
                camera.position.set(3, 2, 2);
                camera.lookAt(0, 0, 0);

                const renderer = new THREE.WebGLRenderer({{ antialias: true }});
                renderer.setSize(container.clientWidth, container.clientHeight);
                container.appendChild(renderer.domElement);

                const controls = new OrbitControls(camera, renderer.domElement);
                controls.enableDamping = true;
                controls.dampingFactor = 0.05;
                controls.rotateSpeed = 1.0;
                controls.zoomSpeed = 1.2;
                controls.panSpeed = 0.8;

                // Lighting
                const ambientLight = new THREE.AmbientLight(0x404060);
                scene.add(ambientLight);
                const mainLight = new THREE.DirectionalLight(0xffffff, 1);
                mainLight.position.set(1, 2, 1);
                scene.add(mainLight);
                const fillLight = new THREE.DirectionalLight(0x88aaff, 0.5);
                fillLight.position.set(-1, 1, -1);
                scene.add(fillLight);
                const backLight = new THREE.DirectionalLight(0xffaa88, 0.3);
                backLight.position.set(0, 1, -1.5);
                scene.add(backLight);

                const gridHelper = new THREE.GridHelper(3, 20, 0x888888, 0x444444);
                scene.add(gridHelper);

                const loader = new GLTFLoader();
                loader.load('{data_uri}', (gltf) => {{
                    scene.add(gltf.scene);
                }}, undefined, (error) => {{
                    console.error(error);
                    document.getElementById('info').innerHTML = '⚠️ Failed to load model';
                }});

                function animate() {{
                    requestAnimationFrame(animate);
                    controls.update();
                    renderer.render(scene, camera);
                }}
                animate();

                // Handle resize
                window.addEventListener('resize', onWindowResize, false);
                function onWindowResize() {{
                    const width = container.clientWidth;
                    const height = container.clientHeight;
                    renderer.setSize(width, height);
                    camera.aspect = width / height;
                    camera.updateProjectionMatrix();
                }}
            </script>
        </div>
        """
        st.components.v1.html(viewer_html, height=550)

        # Download button
        st.download_button(
            label="💾 Download GLB Model",
            data=glb_bytes,
            file_name=f"{obj_type}_model.glb",
            mime="model/gltf-binary"
        )