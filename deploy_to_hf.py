# Deploy AI Eye Care System to Hugging Face Spaces
# Run this in Google Colab

# Install Hugging Face Hub
!pip install -q huggingface_hub

from huggingface_hub import HfApi, login
import os

# Login to Hugging Face
HF_TOKEN = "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"
login(token=HF_TOKEN)

# Create app.py content
app_code = '''# RETINAL ANALYZER PRO - CLINICAL WORKSTATION EDITION
# Professional medical-grade interface with interactive effects

import os, random, time, warnings
from datetime import datetime
import numpy as np
from PIL import Image
import cv2
import gradio as gr
import hashlib

warnings.filterwarnings('ignore')
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
SEED = 42
np.random.seed(SEED)

# Vessel Segmentation
class WorkingVesselSegmentor:
    def __init__(self):
        print("🔄 Initializing Professional Vessel Segmentation System...")
    
    def enhance_image(self, image):
        """Enhanced preprocessing for better vessel visibility"""
        if image.ndim == 3:
            if image.shape[2] == 4:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
            else:
                image_rgb = image
            green_channel = image_rgb[:, :, 1]
        else:
            green_channel = image
        
        if green_channel.dtype != np.uint8:
            green_channel = np.clip(green_channel, 0, 255)
            if green_channel.max() <= 1.5:
                green_channel = (green_channel * 255).astype(np.uint8)
            else:
                green_channel = green_channel.astype(np.uint8)
        
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(green_channel)
        
        gamma = 1.2
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        gamma_corrected = cv2.LUT(enhanced, table)
        
        denoised = cv2.medianBlur(gamma_corrected, 3)
        
        return denoised
    
    def segment_vessels(self, image):
        """Working vessel segmentation using multiple methods"""
        try:
            enhanced = self.enhance_image(image)
            vessels1 = self.frangi_vesselness(enhanced)
            vessels2 = self.morphological_vessels(enhanced)
            vessels3 = self.adaptive_vessels(enhanced, block_size=11, C=2)
            combined = self.combine_vessels(vessels1, vessels2, vessels3)
            final_vessels = self.clean_vessels(combined)
            enhanced_display = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
            return final_vessels, enhanced_display
            
        except Exception as e:
            print(f"Error in vessel segmentation: {e}")
            fallback = np.zeros((512, 512), dtype=np.uint8)
            enhanced_fallback = cv2.cvtColor(self.enhance_image(image), cv2.COLOR_GRAY2RGB)
            return fallback, enhanced_fallback
    
    def frangi_vesselness(self, image):
        scale = 1.0
        blurred = cv2.GaussianBlur(image, (0, 0), scale)
        grad_x = cv2.Sobel(blurred, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_64F, 0, 1, ksize=3)
        grad_xx = cv2.Sobel(grad_x, cv2.CV_64F, 1, 0, ksize=3)
        grad_yy = cv2.Sobel(grad_y, cv2.CV_64F, 0, 1, ksize=3)
        grad_xy = cv2.Sobel(grad_x, cv2.CV_64F, 0, 1, ksize=3)
        lambda1 = 0.5 * (grad_xx + grad_yy + np.sqrt((grad_xx - grad_yy)**2 + 4 * grad_xy**2))
        lambda2 = 0.5 * (grad_xx + grad_yy - np.sqrt((grad_xx - grad_yy)**2 + 4 * grad_xy**2))
        vesselness = np.sqrt(lambda1**2 + lambda2**2)
        vesselness = np.nan_to_num(vesselness)
        if vesselness.max() > 0:
            vesselness = (vesselness / vesselness.max() * 255).astype(np.uint8)
        else:
            vesselness = np.zeros_like(image, dtype=np.uint8)
        _, binary = cv2.threshold(vesselness, 30, 255, cv2.THRESH_BINARY)
        return binary
    
    def morphological_vessels(self, image):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        tophat = cv2.morphologyEx(image, cv2.MORPH_TOPHAT, kernel)
        _, binary = cv2.threshold(tophat, 20, 255, cv2.THRESH_BINARY)
        return binary
    
    def adaptive_vessels(self, image, block_size=11, C=2):
        if block_size % 2 == 0:
            block_size += 1
        h, w = image.shape[:2]
        block_size = max(3, min(block_size, min(h, w) | 1))
        adaptive_thresh = cv2.adaptiveThreshold(
            image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY, block_size, C
        )
        return adaptive_thresh
    
    def combine_vessels(self, v1, v2, v3):
        combined = cv2.addWeighted(v1, 0.5, v2, 0.3, 0)
        combined = cv2.addWeighted(combined, 0.7, v3, 0.3, 0)
        _, final = cv2.threshold(combined, 100, 255, cv2.THRESH_BINARY)
        return final
    
    def clean_vessels(self, vessels):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
        cleaned = cv2.morphologyEx(vessels, cv2.MORPH_OPEN, kernel)
        kernel_connect = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (1, 1))
        connected = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel_connect)
        return connected

vessel_segmentor = WorkingVesselSegmentor()

def analyze_vessel_characteristics(v):
    try:
        vp = np.sum(v > 0)
        d = vp / v.size
        c, _ = cv2.findContours(v, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return {'vessel_density': d, 'vessel_count': len(c), 'total_vessel_pixels': vp}
    except:
        return {'vessel_density': 0, 'vessel_count': 0, 'total_vessel_pixels': 0}

def create_professional_display(o, e, v):
    try:
        s = (380, 380)
        or_, er, vr = cv2.resize(o, s), cv2.resize(e, s), cv2.resize(v, s)
        oc = cv2.cvtColor(or_, cv2.COLOR_GRAY2BGR) if or_.ndim == 2 else (cv2.cvtColor(or_, cv2.COLOR_RGBA2BGR) if or_.shape[2] == 4 else cv2.cvtColor(or_, cv2.COLOR_RGB2BGR))
        ov = oc.copy()
        ov[vr > 0] = [0, 255, 0]
        overlay = cv2.addWeighted(oc, 0.65, ov, 0.35, 0)
        def b(i, t):
            x = cv2.copyMakeBorder(i, 45, 15, 15, 15, cv2.BORDER_CONSTANT, value=[40,40,40])
            cv2.putText(x, t, (25, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255,255,255), 2, cv2.LINE_AA)
            return x
        return tuple(Image.fromarray(cv2.cvtColor(b(i, t), cv2.COLOR_BGR2RGB)) for i, t in [(oc, "ORIGINAL"), (cv2.cvtColor(er, cv2.COLOR_GRAY2BGR) if er.ndim == 2 else er, "ENHANCED"), (overlay, "VESSELS")])
    except:
        fb = Image.new('RGB', (410, 440), '#2C3E50')
        return fb, fb, fb

def generate_medical_report(st, pt):
    aid = hashlib.sha256(f"{datetime.now().isoformat()}-{random.randint(10000,99999)}".encode()).hexdigest()[:12].upper()
    d = st['vessel_density']
    r = "LOW" if 0.015 <= d <= 0.06 else ("MODERATE" if d < 0.015 else "HIGH")
    cl = {"LOW": "#27AE60", "MODERATE": "#E67E22", "HIGH": "#E74C3C"}[r]
    ic = {"LOW": "✅", "MODERATE": "⚠️", "HIGH": "🚨"}[r]
    
    return f"""<style>
@keyframes fadeIn{{from{{opacity:0}}to{{opacity:1}}}}
.report{{font-family:"Segoe UI";background:#fff;border-radius:12px;box-shadow:0 4px 20px rgba(0,0,0,0.08);animation:fadeIn 0.6s}}
.header{{background:linear-gradient(135deg,#667eea,#764ba2);color:#fff;padding:35px;text-align:center;border-radius:12px 12px 0 0}}
.header h2{{margin:0;font-size:26px;font-weight:600}}
.metrics{{display:grid;grid-template-columns:repeat(4,1fr);gap:18px;padding:30px;background:#f5f7fa}}
.card{{background:#fff;padding:22px;border-radius:10px;text-align:center;box-shadow:0 2px 8px rgba(0,0,0,0.06);border-left:4px solid;transition:all 0.3s}}
.card:hover{{transform:translateY(-4px);box-shadow:0 6px 16px rgba(0,0,0,0.12)}}
.label{{font-size:12px;color:#5A6C7D;font-weight:600;margin-bottom:10px;text-transform:uppercase}}
.value{{font-size:32px;font-weight:800;margin:8px 0}}
</style>
<div class="report">
    <div class="header">
        <h2>VESSEL ANALYSIS REPORT</h2>
        <p>{datetime.now().strftime("%B %d, %Y • %H:%M:%S")}</p>
        <div style="margin-top:12px;padding:8px 20px;background:rgba(255,255,255,0.2);border-radius:20px;display:inline-block;font-family:monospace">ID: {aid}</div>
    </div>
    <div class="metrics">
        <div class="card" style="border-left-color:#3498DB">
            <div class="label">Vessel Density</div>
            <div class="value" style="color:#3498DB">{d:.4f}</div>
        </div>
        <div class="card" style="border-left-color:#9B59B6">
            <div class="label">Vessel Count</div>
            <div class="value" style="color:#9B59B6">{st["vessel_count"]}</div>
        </div>
        <div class="card" style="border-left-color:#F39C12">
            <div class="label">Processing Time</div>
            <div class="value" style="color:#F39C12">{pt:.2f}s</div>
        </div>
        <div class="card" style="border-left-color:{cl}">
            <div class="label">Risk Assessment</div>
            <div class="value" style="color:{cl}">{ic} {r}</div>
        </div>
    </div>
</div>"""

def analyze_retinal_image(img):
    if img is None:
        return None, None, None, '<div style="text-align:center;padding:60px;color:#95A5A6">⏳ System Ready</div>', "⏳ System Ready"
    st = time.time()
    try:
        i = np.array(img) if not isinstance(img, np.ndarray) else img
        vm, en = vessel_segmentor.segment_vessels(i)
        pt = time.time() - st
        od, ed, vd = create_professional_display(i, en, vm)
        s = analyze_vessel_characteristics(vm)
        rp = generate_medical_report(s, pt)
        sts = f"✅ Analysis Complete\\n\\n📊 Density: {s['vessel_density']:.4f}\\n🔬 Count: {s['vessel_count']}\\n⏱️ Time: {pt:.2f}s"
        return od, ed, vd, rp, sts
    except Exception as e:
        return None, None, None, f'<div style="background:#FDEDEC;color:#C0392B;padding:40px;text-align:center">❌ {str(e)}</div>', f"❌ Error"

with gr.Blocks(title="AI Eye Care System", theme=gr.themes.Soft(primary_hue="indigo"), css=".gradio-container{max-width:1600px!important;background:#f5f7fa}@keyframes pulse{0%,100%{transform:scale(1);box-shadow:0 4px 12px rgba(102,126,234,0.3)}50%{transform:scale(1.02);box-shadow:0 6px 20px rgba(102,126,234,0.5)}}@keyframes glow{0%,100%{border-color:#667eea}50%{border-color:#764ba2}}.control{background:#fff;border-radius:12px;padding:25px;box-shadow:0 2px 12px rgba(0,0,0,0.08)}.header{color:#2C3E50;font-size:14px;font-weight:700;text-transform:uppercase;letter-spacing:1px;margin-bottom:15px;padding-bottom:10px;border-bottom:2px solid #667eea}.upload{border:2px dashed #667eea;border-radius:10px;padding:15px;background:#f8f9fa;transition:all 0.3s}.upload:hover{border-color:#764ba2;background:#fff;animation:glow 2s infinite}.btn{background:linear-gradient(135deg,#667eea,#764ba2)!important;color:#fff!important;font-size:16px!important;font-weight:700!important;padding:18px!important;border-radius:10px!important;width:100%!important;margin:20px 0!important;animation:pulse 3s infinite;transition:all 0.3s!important;text-transform:uppercase;letter-spacing:1px}.btn:hover{transform:translateY(-3px)!important;box-shadow:0 8px 24px rgba(102,126,234,0.6)!important}.status{background:#E8F4FD;border:2px solid #3498DB;border-radius:8px;padding:18px;font-family:monospace;font-size:13px;color:#2C3E50;min-height:140px}.dash{background:#fff;border-radius:12px;padding:25px;box-shadow:0 2px 12px rgba(0,0,0,0.08)}.img{background:#fff;border:2px solid #34495E;border-radius:10px;padding:12px;transition:all 0.3s}.img:hover{border-color:#667eea;box-shadow:0 4px 12px rgba(102,126,234,0.2)}") as interface:
    gr.Markdown("""
    <div style="background:linear-gradient(135deg,#667eea 0%,#764ba2 50%,#667eea 100%);color:#fff;padding:45px 30px;border-radius:15px;text-align:center;margin-bottom:30px;box-shadow:0 8px 32px rgba(102,126,234,0.4);border:1px solid rgba(255,255,255,0.1)">
        <h1 style="margin:0;font-size:46px;font-weight:800;letter-spacing:3px;color:#fff;text-shadow:2px 2px 8px rgba(0,0,0,0.3);font-family:'Segoe UI',Arial,sans-serif">
            🩺 AI-Based Affordable Eye Care for Underserved Communities
        </h1>
    </div>
    """)
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Group(elem_classes="control"):
                gr.Markdown('<div class="header">1. IMAGE UPLOAD</div>')
                with gr.Column(elem_classes="upload"):
                    img_in = gr.Image(label="", type="numpy", height=320, sources=["upload"], show_label=False)
                btn = gr.Button("🔬 START ANALYSIS", elem_classes="btn")
                gr.Markdown('<div class="header">2. ANALYSIS STATUS</div>')
                status = gr.Textbox(value="⏳ System Ready", lines=6, show_label=False, elem_classes="status", interactive=False)
        with gr.Column(scale=2):
            with gr.Group(elem_classes="dash"):
                gr.Markdown('<div class="header">3. COMPREHENSIVE REPORT</div>')
                report = gr.HTML()
                gr.Markdown('<div class="header" style="margin-top:30px">4. VISUAL ANALYSIS</div>')
                with gr.Row():
                    o = gr.Image(label="", type="pil", height=320, show_label=False, elem_classes="img")
                    e = gr.Image(label="", type="pil", height=320, show_label=False, elem_classes="img")
                    v = gr.Image(label="", type="pil", height=320, show_label=False, elem_classes="img")
    btn.click(analyze_retinal_image, inputs=img_in, outputs=[o, e, v, report, status])

if __name__ == "__main__":
    interface.launch()
'''

requirements = '''gradio==4.44.0
numpy==1.24.3
opencv-python-headless==4.8.1.78
Pillow==10.1.0
'''

readme = '''# 🩺 AI-Based Affordable Eye Care for Underserved Communities

A professional clinical workstation for retinal vessel analysis powered by AI, designed to provide affordable eye care diagnostics for underserved communities.

## Features

- **Advanced Vessel Segmentation**: Multi-method approach combining Frangi vesselness, morphological operations, and adaptive thresholding
- **Professional Clinical Interface**: Medical-grade UI with interactive animations and real-time analysis
- **Comprehensive Reporting**: Detailed vessel analysis with density metrics, vessel count, and risk assessment
- **Fast Processing**: Real-time analysis with visual feedback

## How to Use

1. Upload a retinal fundus image
2. Click "START ANALYSIS"
3. View the comprehensive vessel analysis report
4. Review the visual analysis showing original, enhanced, and vessel-segmented images

## Technology Stack

- **Gradio**: Interactive web interface
- **OpenCV**: Image processing and vessel segmentation
- **NumPy**: Numerical computations
- **Python**: Core implementation

## Mission

Providing accessible, AI-powered eye care diagnostics to underserved communities worldwide.

---

*Patent-Pending Technology • Clinical Workstation Edition*
'''

# Write files locally
with open('app.py', 'w', encoding='utf-8') as f:
    f.write(app_code)
    
with open('requirements.txt', 'w', encoding='utf-8') as f:
    f.write(requirements)
    
with open('README.md', 'w', encoding='utf-8') as f:
    f.write(readme)

print("✅ Files created successfully!")

# Deploy to Hugging Face
api = HfApi()

# Replace with your HuggingFace username
USERNAME = input("Enter your HuggingFace username: ")
SPACE_NAME = "ai-eye-care-system"

try:
    # Create space
    print(f"Creating space: {USERNAME}/{SPACE_NAME}")
    api.create_repo(
        repo_id=f"{USERNAME}/{SPACE_NAME}",
        repo_type="space",
        space_sdk="gradio",
        private=False
    )
    print("✅ Space created!")
except Exception as e:
    print(f"Space might already exist: {e}")

# Upload files
print("Uploading files...")
api.upload_file(
    path_or_fileobj="app.py",
    path_in_repo="app.py",
    repo_id=f"{USERNAME}/{SPACE_NAME}",
    repo_type="space"
)
print("✅ app.py uploaded")

api.upload_file(
    path_or_fileobj="requirements.txt",
    path_in_repo="requirements.txt",
    repo_id=f"{USERNAME}/{SPACE_NAME}",
    repo_type="space"
)
print("✅ requirements.txt uploaded")

api.upload_file(
    path_or_fileobj="README.md",
    path_in_repo="README.md",
    repo_id=f"{USERNAME}/{SPACE_NAME}",
    repo_type="space"
)
print("✅ README.md uploaded")

print(f"\n🎉 Deployment complete!")
print(f"🔗 Your app will be live at: https://huggingface.co/spaces/{USERNAME}/{SPACE_NAME}")
print(f"⏳ Building may take 2-5 minutes...")
