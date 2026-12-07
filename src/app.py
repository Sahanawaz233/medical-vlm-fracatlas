#!/usr/bin/env python3
"""
FracAtlas Clinical Diagnostic Workstation
=========================================
Professional web interface for musculoskeletal radiograph testing:
  - Select dataset radiographs or upload custom X-ray images
  - Run structured VLM diagnostic analysis (Status, Confidence, Findings, Impression)
  - Generate, view, print, and download formal clinical radiology reports (PDF / TXT)
  - Med-VQA clinical query panel (preserved for future enhancements)
"""

import os
import sys
import json
import time
import base64
import hashlib
import argparse
import urllib.parse
from http.server import HTTPServer, SimpleHTTPRequestHandler

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from inference import MedicalVLMInferenceEngine
from report_generator import generate_clinical_report

engine = MedicalVLMInferenceEngine()
engine.load_model()


def get_sample_images():
    """Collect representative fractured and normal sample radiographs from the dataset."""
    samples = []
    frac_dir = os.path.join(PROJECT_DIR, "data/raw/FracAtlas/FracAtlas/images/Fractured")
    norm_dir = os.path.join(PROJECT_DIR, "data/raw/FracAtlas/FracAtlas/images/Non_fractured")

    if os.path.exists(frac_dir):
        for f in sorted(os.listdir(frac_dir))[:6]:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                samples.append({
                    "id": f,
                    "label": f"[Fractured] {f}",
                    "path": os.path.join("data/raw/FracAtlas/FracAtlas/images/Fractured", f)
                })

    if os.path.exists(norm_dir):
        for f in sorted(os.listdir(norm_dir))[:6]:
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                samples.append({
                    "id": f,
                    "label": f"[Normal] {f}",
                    "path": os.path.join("data/raw/FracAtlas/FracAtlas/images/Non_fractured", f)
                })
    return samples


def _resolve_image_path(req):
    """Resolve either a relative/absolute image_path or an uploaded image_base64 payload."""
    image_path = req.get("image_path")
    image_base64 = req.get("image_base64")

    if image_base64:
        temp_dir = os.path.join(PROJECT_DIR, "data", "temp_uploads")
        os.makedirs(temp_dir, exist_ok=True)
        if "," in image_base64:
            image_base64 = image_base64.split(",", 1)[1]
        raw_bytes = base64.b64decode(image_base64)
        digest = hashlib.sha256(raw_bytes).hexdigest()[:16]
        target_path = os.path.join(temp_dir, f"upload_{digest}.jpg")
        if not os.path.exists(target_path):
            with open(target_path, "wb") as f:
                f.write(raw_bytes)
        return target_path

    if image_path:
        return os.path.join(PROJECT_DIR, image_path) if not os.path.isabs(image_path) else image_path

    return None


class SimpleAppHandler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')
        super().end_headers()

    def _send_json(self, status_code, payload):
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(json.dumps(payload).encode("utf-8"))

    def log_message(self, format, *args):
        pass

    def do_OPTIONS(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)

        if parsed.path == "/api/status":
            self._send_json(200, {
                "loaded": engine.is_loaded,
                "model_id": engine.model_id,
                "device": engine.device,
                "mode": f"{engine.model_id} + LoRA ({engine.device.upper()})" if engine.is_loaded else "Clinical Heuristic Fallback"
            })
            return

        if parsed.path == "/api/samples":
            self._send_json(200, get_sample_images())
            return

        if parsed.path.startswith("/api/download/"):
            filename = os.path.basename(urllib.parse.unquote(parsed.path[len("/api/download/"):]))
            reports_dir = os.path.join(PROJECT_DIR, "reports")
            full_path = os.path.join(reports_dir, filename)
            if not filename or not os.path.isfile(full_path):
                self.send_error(404, "Report file not found")
                return
            content_type = "application/pdf" if filename.lower().endswith(".pdf") else "text/plain; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            with open(full_path, "rb") as f:
                self.wfile.write(f.read())
            return

        if parsed.path.startswith("/image/"):
            rel_path = urllib.parse.unquote(parsed.path[7:])
            full_path = os.path.join(PROJECT_DIR, rel_path)
            if os.path.exists(full_path):
                self.send_response(200)
                content_type = "image/jpeg" if full_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
                self.send_header("Content-Type", content_type)
                self.end_headers()
                with open(full_path, "rb") as f:
                    self.wfile.write(f.read())
                return
            self.send_error(404, "Image not found")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(HTML_CONTENT.encode("utf-8"))

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        content_length = int(self.headers.get('Content-Length', 0))
        post_data = self.rfile.read(content_length)

        try:
            req = json.loads(post_data.decode("utf-8"))
        except Exception:
            req = {}

        if parsed.path == "/api/diagnose":
            target_path = _resolve_image_path(req)
            if not target_path:
                self._send_json(400, {"error": "No radiograph image provided."})
                return
            try:
                diag = engine.diagnose_xray(target_path)
                self._send_json(200, diag)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if parsed.path == "/api/vqa":
            target_path = _resolve_image_path(req)
            question = req.get("question", "")
            history = req.get("history", [])
            if not target_path:
                self._send_json(400, {"error": "Please select or upload an X-ray image first."})
                return
            try:
                res = engine.answer_query_with_sources(target_path, question, history=history)
                self._send_json(200, res)
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        if parsed.path == "/api/report":
            target_path = _resolve_image_path(req)
            if not target_path:
                self._send_json(400, {"error": "No radiograph image provided."})
                return
            try:
                diag = engine.diagnose_xray(target_path)
                rep = generate_clinical_report(diag, output_dir=os.path.join(PROJECT_DIR, "reports"))
                self._send_json(200, {
                    "report_text": rep["report_text"],
                    "report_data": rep["report_data"],
                    "pdf_filename": os.path.basename(rep["pdf_path"]) if rep.get("pdf_path") else None,
                    "txt_filename": os.path.basename(rep["txt_path"]) if rep.get("txt_path") else None,
                })
            except Exception as e:
                self._send_json(500, {"error": str(e)})
            return

        self.send_error(404, "Endpoint not found")


HTML_CONTENT = r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>FracAtlas VLM — Clinical Diagnostic Workstation</title>
    <style>
        *, *::before, *::after { box-sizing: border-box; }
        body {
            margin: 0;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Arial, sans-serif;
            background: #edf3fa;
            color: #0f172a;
            line-height: 1.5;
        }

        /* Top Clinical Header */
        .topbar {
            background: linear-gradient(120deg, #0b1630 0%, #153e75 58%, #0d6e6e 100%);
            color: #ffffff;
            border-bottom: 3px solid #38bdf8;
            padding: 16px 28px;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.14);
        }
        .topbar-inner {
            max-width: 1380px;
            margin: 0 auto;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            flex-wrap: wrap;
        }
        .brand-wrap {
            display: flex;
            align-items: center;
            gap: 14px;
        }
        .brand-icon {
            width: 42px;
            height: 42px;
            border-radius: 8px;
            background: rgba(56, 189, 248, 0.16);
            border: 1px solid rgba(56, 189, 248, 0.45);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #7dd3fc;
            flex-shrink: 0;
        }
        .brand-title {
            font-size: 19px;
            font-weight: 700;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .brand-sub {
            font-size: 12.5px;
            color: #cbd5e1;
            margin-top: 2px;
        }
        .header-right {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-wrap: wrap;
        }
        .project-pill {
            background: rgba(255, 255, 255, 0.12);
            border: 1px solid rgba(255, 255, 255, 0.25);
            color: #e0f2fe;
            padding: 6px 12px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }
        .engine-badge {
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background: rgba(15, 23, 42, 0.65);
            border: 1px solid rgba(52, 211, 153, 0.45);
            color: #ecfdf5;
            padding: 6px 13px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 600;
        }
        .engine-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background: #34d399;
            display: inline-block;
        }

        /* Main Workspace Grid */
        .workspace {
            max-width: 1380px;
            margin: 22px auto;
            padding: 0 24px 36px;
            display: grid;
            grid-template-columns: 450px 1fr;
            gap: 22px;
            align-items: start;
        }
        @media (max-width: 1000px) {
            .workspace { grid-template-columns: 1fr; }
        }

        .card {
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 18px 20px;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
        }
        .card-accent-blue { border-top: 3px solid #2563eb; }
        .card-accent-teal { border-top: 3px solid #0d9488; }
        .card-accent-indigo { border-top: 3px solid #4f46e5; }
        .card + .card { margin-top: 18px; }

        .card-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid #e2e8f0;
            padding-bottom: 10px;
            margin-bottom: 14px;
        }
        .card-title-group {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .card-title-icon {
            width: 26px;
            height: 26px;
            border-radius: 5px;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
            font-weight: 700;
        }
        .icon-blue { background: #dbeafe; color: #1d4ed8; }
        .icon-indigo { background: #e0e7ff; color: #4338ca; }
        .card-title {
            font-size: 13px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0f172a;
            margin: 0;
        }
        .card-meta {
            font-size: 11.5px;
            font-weight: 600;
            color: #475569;
            background: #f1f5f9;
            padding: 3px 8px;
            border-radius: 4px;
            border: 1px solid #e2e8f0;
        }

        /* Form Controls */
        label.field-label {
            display: block;
            font-size: 12.5px;
            font-weight: 700;
            color: #1e293b;
            margin-bottom: 6px;
        }
        select, input[type="text"] {
            width: 100%;
            padding: 9px 12px;
            border: 1px solid #cbd5e1;
            border-radius: 5px;
            font-size: 13.5px;
            color: #0f172a;
            background: #ffffff;
        }
        select:focus, input[type="text"]:focus {
            outline: 2px solid #2563eb;
            outline-offset: -1px;
        }

        .upload-box {
            margin-top: 14px;
            padding: 12px 14px;
            border: 1.5px dashed #60a5fa;
            border-radius: 6px;
            background: #eff6ff;
        }
        .upload-box input[type="file"] {
            width: 100%;
            font-size: 13px;
            color: #1e3a8a;
        }

        /* DICOM-style Viewport */
        .viewer-frame {
            margin-top: 14px;
            background: #070b14;
            border: 2px solid #1e293b;
            border-radius: 6px;
            overflow: hidden;
        }
        .viewer-topbar {
            background: #0f172a;
            border-bottom: 1px solid #1e293b;
            padding: 6px 12px;
            display: flex;
            justify-content: space-between;
            font-size: 11px;
            font-weight: 600;
            color: #38bdf8;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .viewer-canvas {
            position: relative;
            width: 100%;
            height: 360px;
            display: flex;
            align-items: center;
            justify-content: center;
            padding: 10px;
            background: radial-gradient(circle at center, #0f172a 0%, #050810 100%);
        }
        .viewer-stage {
            position: relative;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            max-width: 100%;
            max-height: 100%;
        }
        .viewer-canvas img {
            max-width: 100%;
            max-height: 340px;
            object-fit: contain;
            display: block;
        }
        .bbox-overlay {
            position: absolute;
            border: 2.5px solid #ef4444;
            background: rgba(239, 68, 68, 0.14);
            pointer-events: none;
            display: none;
        }
        .bbox-tag {
            position: absolute;
            top: -20px;
            left: -2px;
            background: #dc2626;
            color: #ffffff;
            font-size: 10px;
            font-weight: 700;
            padding: 1px 6px;
            border-radius: 2px;
            white-space: nowrap;
        }
        .viewer-footer {
            background: #0f172a;
            border-top: 1px solid #1e293b;
            padding: 7px 12px;
            display: flex;
            justify-content: space-between;
            font-size: 11.5px;
            color: #93c5fd;
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }

        /* Buttons */
        .btn-row {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 14px;
        }
        button, .btn-link {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            gap: 7px;
            padding: 10px 14px;
            border-radius: 5px;
            font-size: 13.5px;
            font-weight: 600;
            cursor: pointer;
            border: 1px solid transparent;
            text-decoration: none;
        }
        .btn-primary {
            background: #2563eb;
            color: #ffffff;
        }
        .btn-primary:hover { background: #1d4ed8; }
        .btn-teal {
            background: #0f766e;
            color: #ffffff;
        }
        .btn-teal:hover { background: #115e59; }
        .btn-indigo {
            background: #4f46e5;
            color: #ffffff;
        }
        .btn-indigo:hover { background: #4338ca; }
        .btn-outline {
            background: #ffffff;
            color: #1e293b;
            border-color: #cbd5e1;
            padding: 7px 12px;
            font-size: 12.5px;
        }
        .btn-outline:hover { background: #f1f5f9; }
        button:disabled {
            opacity: 0.6;
            cursor: not-allowed;
        }

        /* Tabs */
        .tab-bar {
            display: flex;
            gap: 6px;
            border-bottom: 2px solid #e2e8f0;
            margin-bottom: 16px;
        }
        .tab-btn {
            background: #f8fafc;
            color: #475569;
            border: 1px solid #e2e8f0;
            border-bottom: none;
            border-radius: 6px 6px 0 0;
            padding: 9px 18px;
            font-size: 13.5px;
            font-weight: 700;
        }
        .tab-btn.active {
            color: #1d4ed8;
            background: #eff6ff;
            border-color: #93c5fd;
            box-shadow: inset 0 -2px 0 #2563eb;
        }

        /* Diagnostic Structured View */
        .placeholder-box {
            background: #f8fafc;
            border: 1px dashed #cbd5e1;
            border-radius: 6px;
            padding: 30px 20px;
            text-align: center;
            color: #475569;
            font-size: 13.5px;
        }
        .status-banner {
            padding: 13px 16px;
            border-radius: 6px;
            border: 1px solid;
            border-left: 5px solid;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            flex-wrap: wrap;
        }
        .status-positive {
            background: #fef2f2;
            border-color: #fecaca;
            border-left-color: #dc2626;
            color: #991b1b;
        }
        .status-negative {
            background: #ecfdf5;
            border-color: #a7f3d0;
            border-left-color: #059669;
            color: #065f46;
        }
        .status-label {
            font-size: 14.5px;
            font-weight: 700;
            letter-spacing: 0.01em;
        }
        .status-sub {
            font-size: 12px;
            font-weight: 600;
            background: rgba(255, 255, 255, 0.75);
            padding: 3px 9px;
            border-radius: 12px;
        }

        .kpi-grid {
            display: grid;
            grid-template-columns: repeat(3, 1fr);
            gap: 12px;
            margin-top: 14px;
        }
        @media (max-width: 640px) {
            .kpi-grid { grid-template-columns: 1fr; }
        }
        .kpi-card {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-top: 3px solid #2563eb;
            border-radius: 6px;
            padding: 11px 13px;
        }
        .kpi-card.kpi-teal { border-top-color: #0d9488; }
        .kpi-card.kpi-amber { border-top-color: #d97706; }
        .kpi-label {
            font-size: 11px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #475569;
        }
        .kpi-value {
            font-size: 15px;
            font-weight: 700;
            color: #0f172a;
            margin-top: 4px;
            word-break: break-word;
        }
        .conf-track {
            width: 100%;
            height: 6px;
            background: #e2e8f0;
            border-radius: 3px;
            margin-top: 7px;
            overflow: hidden;
        }
        .conf-fill {
            height: 100%;
            background: #0d9488;
        }

        .section-block {
            margin-top: 16px;
        }
        .section-heading {
            font-size: 12px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #1e3a8a;
            margin-bottom: 7px;
        }
        .findings-panel {
            background: #f8fafc;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 14px 16px;
            font-size: 13.5px;
            color: #1e293b;
            line-height: 1.65;
        }
        .findings-panel p { margin: 0 0 8px; }
        .findings-panel p:last-child { margin-bottom: 0; }
        .impression-box {
            background: #eff6ff;
            border: 1px solid #bfdbfe;
            border-left: 4px solid #2563eb;
            border-radius: 6px;
            padding: 12px 15px;
            font-size: 13.5px;
            font-weight: 600;
            color: #0f172a;
        }

        /* Formal Radiology Report Sheet */
        .report-toolbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
            margin-bottom: 12px;
            flex-wrap: wrap;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
            padding: 10px 12px;
            border-radius: 6px;
        }
        .report-actions {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
        }
        .report-sheet {
            background: #ffffff;
            border: 1px solid #94a3b8;
            border-radius: 6px;
            overflow: hidden;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.06);
        }
        .report-sheet-header {
            background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 100%);
            color: #ffffff;
            padding: 16px 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 10px;
            border-bottom: 3px solid #0d9488;
        }
        .report-dept {
            font-size: 14.5px;
            font-weight: 700;
            letter-spacing: 0.03em;
        }
        .report-doc-title {
            font-size: 12px;
            color: #bae6fd;
            margin-top: 2px;
        }
        .report-status-pill {
            font-size: 11px;
            font-weight: 700;
            padding: 5px 11px;
            border: 1px solid rgba(255, 255, 255, 0.3);
            border-radius: 4px;
            color: #ffffff;
            background: rgba(15, 23, 42, 0.45);
        }
        .report-body {
            padding: 18px 20px;
        }
        .meta-table {
            width: 100%;
            border-collapse: collapse;
            margin-bottom: 14px;
            font-size: 12.5px;
        }
        .meta-table th, .meta-table td {
            border: 1px solid #cbd5e1;
            padding: 7px 10px;
            text-align: left;
        }
        .meta-table th {
            background: #eff6ff;
            color: #1e3a8a;
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            width: 17%;
        }
        .meta-table td {
            color: #0f172a;
            font-weight: 600;
            width: 33%;
        }
        .report-sec {
            margin-top: 14px;
        }
        .report-sec-title {
            font-size: 11.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #0f766e;
            border-bottom: 1.5px solid #ccfbf1;
            padding-bottom: 4px;
            margin-bottom: 6px;
        }
        .report-sec-content {
            font-size: 13px;
            color: #1e293b;
            line-height: 1.65;
        }
        .report-sec-content p { margin: 0 0 6px; }
        .report-sec-content p:last-child { margin-bottom: 0; }
        .report-footer {
            margin-top: 18px;
            padding: 10px 12px;
            background: #f8fafc;
            border-top: 1px solid #cbd5e1;
            border-radius: 4px;
            font-size: 11.5px;
            color: #475569;
        }

        /* Med-VQA Panel */
        .vqa-chips {
            display: flex;
            flex-wrap: wrap;
            gap: 6px;
            margin-bottom: 10px;
        }
        .vqa-chip {
            background: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            border-radius: 14px;
            padding: 4px 11px;
            font-size: 12px;
            font-weight: 600;
            cursor: pointer;
        }
        .vqa-chip:hover {
            background: #e0e7ff;
            border-color: #818cf8;
        }
        .chat-row {
            display: flex;
            gap: 8px;
        }
        .chat-row input { flex: 1; }
        .vqa-thread {
            margin-top: 12px;
            background: #f1f5f9;
            border: 1px solid #cbd5e1;
            border-radius: 6px;
            padding: 14px;
            min-height: 130px;
            max-height: 440px;
            overflow-y: auto;
            display: flex;
            flex-direction: column;
            gap: 12px;
        }
        .vqa-empty {
            color: #64748b;
            font-size: 13px;
            text-align: center;
            padding: 20px 10px;
        }
        .vqa-msg {
            padding: 11px 14px;
            border-radius: 7px;
            font-size: 13.5px;
            line-height: 1.6;
        }
        .vqa-msg-user {
            max-width: 82%;
            align-self: flex-end;
            background: #4f46e5;
            border: 1px solid #4338ca;
            color: #ffffff;
        }
        .vqa-msg-user .vqa-msg-role {
            color: #e0e7ff;
        }
        .vqa-msg-ai {
            max-width: 95%;
            align-self: flex-start;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-left: 4px solid #4f46e5;
            color: #0f172a;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .vqa-msg-role {
            font-size: 10.5px;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #4338ca;
            margin-bottom: 5px;
        }
        .vqa-msg-body p { margin: 0 0 7px; }
        .vqa-msg-body p:last-child { margin-bottom: 0; }
        .vqa-sec-label {
            display: block;
            font-size: 12px;
            font-weight: 700;
            color: #312e81;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-top: 8px;
            margin-bottom: 3px;
        }
        .vqa-sec-label:first-child { margin-top: 0; }
        .vqa-msg-body ul {
            margin: 4px 0 8px 18px;
            padding: 0;
        }
        .vqa-msg-body li {
            margin-bottom: 4px;
        }
        .vqa-sources {
            margin-top: 8px;
            padding-top: 6px;
            border-top: 1px dashed #cbd5e1;
            display: flex;
            flex-wrap: wrap;
            gap: 5px;
            align-items: center;
            font-size: 11px;
            color: #475569;
        }
        .vqa-src-pill {
            background: #eef2ff;
            color: #3730a3;
            border: 1px solid #c7d2fe;
            border-radius: 10px;
            padding: 1px 7px;
            font-size: 10.5px;
            font-weight: 600;
        }
        .vqa-status-bar {
            margin-top: 8px;
            font-size: 12px;
            font-weight: 600;
            color: #4338ca;
            background: #eef2ff;
            border: 1px solid #c7d2fe;
            border-radius: 4px;
            padding: 6px 10px;
            display: none;
        }

        /* Loading Modal Overlay */
        .loading-overlay {
            position: fixed;
            inset: 0;
            background: rgba(15, 23, 42, 0.62);
            display: none;
            align-items: center;
            justify-content: center;
            z-index: 9999;
            padding: 20px;
        }
        .loading-modal {
            width: 100%;
            max-width: 450px;
            background: #ffffff;
            border: 1px solid #cbd5e1;
            border-top: 4px solid #2563eb;
            border-radius: 8px;
            box-shadow: 0 18px 40px rgba(15, 23, 42, 0.28);
            overflow: hidden;
        }
        .loading-header {
            background: linear-gradient(120deg, #0b1630 0%, #153e75 65%, #0d6e6e 100%);
            color: #ffffff;
            padding: 14px 18px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 10px;
        }
        .loading-title {
            font-size: 14.5px;
            font-weight: 700;
            margin: 0;
        }
        .loading-timer {
            font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
            font-size: 12px;
            font-weight: 700;
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(125, 211, 252, 0.45);
            color: #bae6fd;
            padding: 3px 9px;
            border-radius: 12px;
        }
        .loading-body {
            padding: 16px 18px 18px;
        }
        .loading-meta {
            font-size: 12.5px;
            color: #475569;
            margin-bottom: 12px;
        }
        .loading-meta strong { color: #0f172a; }
        .loading-bar-track {
            width: 100%;
            height: 8px;
            background: #e2e8f0;
            border-radius: 4px;
            overflow: hidden;
            margin-bottom: 14px;
        }
        .loading-bar-fill {
            height: 100%;
            width: 20%;
            background: linear-gradient(90deg, #2563eb 0%, #0d9488 100%);
        }
        .loading-steps {
            list-style: none;
            margin: 0;
            padding: 0;
            display: flex;
            flex-direction: column;
            gap: 8px;
        }
        .loading-step {
            display: flex;
            align-items: center;
            gap: 9px;
            font-size: 12.5px;
            color: #64748b;
            padding: 7px 10px;
            border-radius: 5px;
            background: #f8fafc;
            border: 1px solid #e2e8f0;
        }
        .loading-step.active {
            color: #1e3a8a;
            background: #eff6ff;
            border-color: #93c5fd;
            font-weight: 600;
        }
        .loading-step.done {
            color: #065f46;
            background: #ecfdf5;
            border-color: #a7f3d0;
            font-weight: 600;
        }
        .step-badge {
            width: 20px;
            height: 20px;
            border-radius: 50%;
            background: #cbd5e1;
            color: #0f172a;
            font-size: 11px;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
            flex-shrink: 0;
        }
        .loading-step.active .step-badge { background: #2563eb; color: #ffffff; }
        .loading-step.done .step-badge { background: #059669; color: #ffffff; }
        .loading-hint {
            margin-top: 12px;
            font-size: 11.5px;
            color: #64748b;
            text-align: center;
        }

        /* Print Stylesheet: Print only the formal Clinical Report */
        @media print {
            body { background: #ffffff; }
            .topbar, .left-pane, .tab-bar, .report-toolbar, .vqa-card, #diagTab, .loading-overlay {
                display: none !important;
            }
            .workspace {
                display: block;
                margin: 0;
                padding: 0;
                max-width: 100%;
            }
            .right-main-card {
                border: none;
                box-shadow: none;
                padding: 0;
            }
            #reportTab { display: block !important; }
            .report-sheet { border: 1px solid #94a3b8; box-shadow: none; }
        }
    </style>
</head>
<body>

<header class="topbar">
    <div class="topbar-inner">
        <div class="brand-wrap">
            <div class="brand-icon" aria-hidden="true">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
                    <path d="M12 5v14M5 12h14"/>
                </svg>
            </div>
            <div>
                <h1 class="brand-title">FracAtlas VLM — Musculoskeletal Diagnostic Workstation</h1>
                <div class="brand-sub">Multimodal Radiograph Fracture Detection &amp; Clinical Radiology Reporting</div>
            </div>
        </div>
        <div class="header-right">
            <span class="project-pill">FracAtlas Benchmark</span>
            <div class="engine-badge">
                <span class="engine-dot"></span>
                <span id="engineStatusText">Loading engine status...</span>
            </div>
        </div>
    </div>
</header>

<main class="workspace">
    <!-- LEFT COLUMN: Radiograph Selection & Viewer -->
    <section class="left-pane">
        <div class="card card-accent-blue">
            <div class="card-header">
                <div class="card-title-group">
                    <span class="card-title-icon icon-blue">DX</span>
                    <h2 class="card-title">Radiograph Input</h2>
                </div>
                <span class="card-meta">X-Ray Acquisition</span>
            </div>

            <label class="field-label" for="sampleSelect">1. Select Dataset Sample</label>
            <select id="sampleSelect" onchange="onSelectSample()">
                <option value="">-- Loading samples --</option>
            </select>

            <div class="upload-box">
                <label class="field-label" for="uploadInput">2. Or Upload Custom Radiograph</label>
                <input type="file" id="uploadInput" accept="image/*" onchange="onUploadImage(event)">
            </div>

            <div class="viewer-frame">
                <div class="viewer-topbar">
                    <span>Radiograph Viewport</span>
                    <span>Musculoskeletal DX</span>
                </div>
                <div class="viewer-canvas">
                    <div class="viewer-stage">
                        <img id="previewImg" src="" alt="Selected Radiograph Preview" style="display:none;">
                        <div id="bboxOverlay" class="bbox-overlay"><span class="bbox-tag">Suspected Fracture Region</span></div>
                    </div>
                    <span id="noImgText" style="color: #64748b; font-size: 13px;">No radiograph selected</span>
                </div>
                <div class="viewer-footer">
                    <span id="viewerFilename">FILE: None</span>
                    <span id="viewerSource">SOURCE: —</span>
                </div>
            </div>

            <div class="btn-row">
                <button id="btnDiagnose" class="btn-primary" onclick="runDiagnosis()">Run Diagnosis</button>
                <button id="btnReport" class="btn-teal" onclick="generateReport()">Generate Clinical Report</button>
            </div>
        </div>
    </section>

    <!-- RIGHT COLUMN: Diagnostic Panel, Report Sheet & Med-VQA -->
    <section class="right-pane">
        <div class="card card-accent-teal right-main-card">
            <div class="tab-bar">
                <button id="tabBtnDiag" class="tab-btn active" onclick="switchTab('diag')">Diagnostic Analysis</button>
                <button id="tabBtnReport" class="tab-btn" onclick="switchTab('report')">Clinical Radiology Report</button>
            </div>

            <!-- TAB 1: STRUCTURED DIAGNOSTIC ANALYSIS -->
            <div id="diagTab">
                <div id="diagPlaceholder" class="placeholder-box">
                    Select a sample radiograph or upload an X-ray, then click <strong>Run Diagnosis</strong>.
                </div>
                <div id="diagContent" style="display:none;"></div>
            </div>

            <!-- TAB 2: FORMAL RADIOLOGY REPORT -->
            <div id="reportTab" style="display:none;">
                <div id="reportPlaceholder" class="placeholder-box">
                    Click <strong>Generate Clinical Report</strong> to produce a structured radiology report with PDF export.
                </div>
                <div id="reportContent" style="display:none;"></div>
            </div>
        </div>

        <!-- Med-VQA Section -->
        <div class="card card-accent-indigo vqa-card">
            <div class="card-header">
                <div class="card-title-group">
                    <span class="card-title-icon icon-indigo">QA</span>
                    <h2 class="card-title">Med-VQA Clinical &amp; Patient Assistant</h2>
                </div>
                <div style="display:flex; align-items:center; gap:8px;">
                    <span class="card-meta">Book-RAG (OpenStax + Orthopedic KB)</span>
                    <button type="button" class="btn-outline" style="padding:4px 9px; font-size:11.5px;" onclick="clearVQAChat()">Clear Chat</button>
                </div>
            </div>

            <div class="vqa-chips" aria-label="Quick demo questions">
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('What is the problem in this X-ray?')">What is the problem in this X-ray?</button>
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('Which bones are visible?')">Which bones are visible?</button>
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('Where is the fracture located?')">Where is the fracture located?</button>
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('How long will it take to recover?')">How long will it take to recover?</button>
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('Do I need a cast or surgery?')">Do I need a cast or surgery?</button>
                <button type="button" class="vqa-chip" onclick="askQuickQuestion('Is any surgical hardware present?')">Is any surgical hardware present?</button>
            </div>

            <div class="chat-row">
                <input type="text" id="vqaInput" placeholder="Ask anything about this X-ray (clinical or patient question)..." onkeypress="if(event.key==='Enter') sendVQA()">
                <button id="btnVqaAsk" class="btn-indigo" onclick="sendVQA()">Ask</button>
            </div>
            <div id="vqaStatusBar" class="vqa-status-bar">Analyzing radiograph &amp; generating answer...</div>
            <div id="vqaThread" class="vqa-thread">
                <div class="vqa-empty">Ask a question above or click a quick question chip to start a grounded conversation about this X-ray.</div>
            </div>
        </div>
    </section>
</main>

<!-- Clinical Processing Modal Popup -->
<div id="loadingOverlay" class="loading-overlay" role="dialog" aria-modal="true" aria-labelledby="loadingModalTitle">
    <div class="loading-modal">
        <div class="loading-header">
            <h3 id="loadingModalTitle" class="loading-title">Analyzing Musculoskeletal Radiograph</h3>
            <span id="loadingTimer" class="loading-timer">Elapsed: 00:00</span>
        </div>
        <div class="loading-body">
            <div class="loading-meta">
                Study: <strong id="loadingFileLabel">—</strong> &nbsp;|&nbsp;
                Engine: <strong id="loadingEngineLabel">CUDA GPU</strong>
            </div>
            <div class="loading-bar-track">
                <div id="loadingBarFill" class="loading-bar-fill"></div>
            </div>
            <ul class="loading-steps">
                <li id="lstep1" class="loading-step active"><span class="step-badge">1</span><span>Screening radiograph with DenseNet-121 fracture detector...</span></li>
                <li id="lstep2" class="loading-step"><span class="step-badge">2</span><span>Running Qwen2-VL-2B multimodal clinical interpretation...</span></li>
                <li id="lstep3" class="loading-step"><span class="step-badge">3</span><span id="lstep3Text">Structuring clinical findings &amp; diagnostic impression...</span></li>
            </ul>
            <div class="loading-hint">Please wait — GPU inference typically completes in 10 to 25 seconds.</div>
        </div>
    </div>
</div>

<script>
    let currentImagePath = "";
    let currentImageBase64 = null;
    let currentFileName = "None";
    let loadingTimerId = null;
    let loadingStartMs = 0;
    let vqaHistory = [];
    let vqaTimerId = null;

    function clearBoundingBoxOverlay() {
        const box = document.getElementById('bboxOverlay');
        if (box) box.style.display = 'none';
    }

    function drawBoundingBoxOverlay(bboxStr) {
        clearBoundingBoxOverlay();
        if (!bboxStr) return;
        const m = String(bboxStr).match(/\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]/);
        if (!m) return;
        const img = document.getElementById('previewImg');
        if (!img || !img.naturalWidth || !img.naturalHeight) return;
        const [x1, y1, x2, y2] = [parseFloat(m[1]), parseFloat(m[2]), parseFloat(m[3]), parseFloat(m[4])];
        const box = document.getElementById('bboxOverlay');
        box.style.left = ((x1 / img.naturalWidth) * 100).toFixed(2) + '%';
        box.style.top = ((y1 / img.naturalHeight) * 100).toFixed(2) + '%';
        box.style.width = (((x2 - x1) / img.naturalWidth) * 100).toFixed(2) + '%';
        box.style.height = (((y2 - y1) / img.naturalHeight) * 100).toFixed(2) + '%';
        box.style.display = 'block';
    }

    function setLoadingStage(stageNum) {
        const s1 = document.getElementById('lstep1');
        const s2 = document.getElementById('lstep2');
        const s3 = document.getElementById('lstep3');
        const fill = document.getElementById('loadingBarFill');
        [s1, s2, s3].forEach(el => { el.classList.remove('active', 'done'); });
        if (stageNum === 1) {
            s1.classList.add('active');
            fill.style.width = '28%';
        } else if (stageNum === 2) {
            s1.classList.add('done');
            s2.classList.add('active');
            fill.style.width = '68%';
        } else {
            s1.classList.add('done');
            s2.classList.add('done');
            s3.classList.add('active');
            fill.style.width = '94%';
        }
    }

    function showLoadingModal(title, step3Label) {
        document.getElementById('loadingModalTitle').textContent = title;
        document.getElementById('loadingFileLabel').textContent = currentFileName || 'Radiograph';
        document.getElementById('loadingEngineLabel').textContent = document.getElementById('engineStatusText').textContent || 'CUDA GPU';
        document.getElementById('lstep3Text').textContent = step3Label || 'Structuring clinical findings & diagnostic impression...';

        loadingStartMs = Date.now();
        document.getElementById('loadingTimer').textContent = 'Elapsed: 00:00';
        setLoadingStage(1);
        document.getElementById('loadingOverlay').style.display = 'flex';

        if (loadingTimerId) clearInterval(loadingTimerId);
        loadingTimerId = setInterval(() => {
            const sec = Math.floor((Date.now() - loadingStartMs) / 1000);
            const mm = String(Math.floor(sec / 60)).padStart(2, '0');
            const ss = String(sec % 60).padStart(2, '0');
            document.getElementById('loadingTimer').textContent = `Elapsed: ${mm}:${ss}`;
            if (sec >= 2 && sec < 12) setLoadingStage(2);
            else if (sec >= 12) setLoadingStage(3);
        }, 500);
    }

    function hideLoadingModal() {
        if (loadingTimerId) {
            clearInterval(loadingTimerId);
            loadingTimerId = null;
        }
        document.getElementById('loadingOverlay').style.display = 'none';
    }

    function escapeHtml(str) {
        if (str === null || str === undefined) return "";
        return String(str)
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function formatClinicalParagraphs(text) {
        if (!text) return "<p>No findings recorded.</p>";
        const lines = String(text)
            .replace(/\*\*(.*?)\*\*/g, "$1")
            .split(/\n+/)
            .map(l => l.trim())
            .filter(Boolean);

        return lines.map(line => {
            const match = line.match(/^(\d+\.\s*[^:]+:|EXAMINATION:|FINDINGS:|IMPRESSION:)(.*)$/i);
            if (match) {
                return `<p><strong>${escapeHtml(match[1])}</strong>${escapeHtml(match[2])}</p>`;
            }
            return `<p>${escapeHtml(line)}</p>`;
        }).join("");
    }

    function switchTab(tab) {
        const isDiag = tab === 'diag';
        document.getElementById('diagTab').style.display = isDiag ? 'block' : 'none';
        document.getElementById('reportTab').style.display = isDiag ? 'none' : 'block';
        document.getElementById('tabBtnDiag').classList.toggle('active', isDiag);
        document.getElementById('tabBtnReport').classList.toggle('active', !isDiag);
    }

    async function loadEngineStatus() {
        try {
            const res = await fetch('/api/status');
            const data = await res.json();
            document.getElementById('engineStatusText').textContent = data.mode || 'Engine Ready';
        } catch (e) {
            document.getElementById('engineStatusText').textContent = 'Engine Connected';
        }
    }

    async function loadSamples() {
        try {
            const res = await fetch('/api/samples');
            const samples = await res.json();
            const select = document.getElementById('sampleSelect');
            select.innerHTML = '<option value="">-- Choose a test radiograph --</option>';
            samples.forEach(s => {
                const opt = document.createElement('option');
                opt.value = s.path;
                opt.textContent = s.label;
                select.appendChild(opt);
            });

            if (samples.length > 0) {
                select.selectedIndex = 1;
                onSelectSample();
            }
        } catch (e) {
            console.error('Failed loading samples:', e);
        }
    }

    function resetOutputs() {
        clearBoundingBoxOverlay();
        document.getElementById('diagContent').style.display = 'none';
        document.getElementById('diagPlaceholder').style.display = 'block';
        document.getElementById('diagPlaceholder').innerHTML = 'Radiograph loaded. Click <strong>Run Diagnosis</strong> to analyze.';
        document.getElementById('reportContent').style.display = 'none';
        document.getElementById('reportPlaceholder').style.display = 'block';
        clearVQAChat();
        switchTab('diag');
    }

    function onSelectSample() {
        const select = document.getElementById('sampleSelect');
        const path = select.value;
        if (!path) return;

        currentImagePath = path;
        currentImageBase64 = null;
        document.getElementById('uploadInput').value = "";
        currentFileName = path.split(/[\\/]/).pop();

        const img = document.getElementById('previewImg');
        img.src = '/image/' + encodeURIComponent(path);
        img.style.display = 'block';
        document.getElementById('noImgText').style.display = 'none';
        document.getElementById('viewerFilename').textContent = 'FILE: ' + currentFileName;
        document.getElementById('viewerSource').textContent = 'SOURCE: FracAtlas Dataset';

        resetOutputs();
    }

    function onUploadImage(e) {
        const file = e.target.files[0];
        if (!file) return;

        const reader = new FileReader();
        reader.onload = function(evt) {
            currentImageBase64 = evt.target.result;
            currentImagePath = "";
            currentFileName = file.name;
            document.getElementById('sampleSelect').selectedIndex = 0;

            const img = document.getElementById('previewImg');
            img.src = evt.target.result;
            img.style.display = 'block';
            document.getElementById('noImgText').style.display = 'none';
            document.getElementById('viewerFilename').textContent = 'FILE: ' + currentFileName;
            document.getElementById('viewerSource').textContent = 'SOURCE: Custom Upload';

            resetOutputs();
        };
        reader.readAsDataURL(file);
    }

    function buildImagePayload(extra) {
        const base = currentImageBase64 ? { image_base64: currentImageBase64 } : { image_path: currentImagePath };
        return Object.assign(base, extra || {});
    }

    function renderDiagnosisResult(data) {
        if (!data || data.error) return;
        const isFrac = Boolean(data.fracture_detected);
        const confNum = Math.max(0, Math.min(100, (data.confidence || 0) * 100));
        const confPct = confNum.toFixed(1) + "%";
        const site = data.anatomic_site || "Musculoskeletal Extremity";
        const locText = isFrac
            ? (data.bounding_box ? `${site} (${data.bounding_box})` : site)
            : "None (Intact)";
        const bannerClass = isFrac ? "status-positive" : "status-negative";
        const statusText = isFrac ? "POSITIVE — ACUTE FRACTURE DETECTED" : "NEGATIVE — NO FRACTURE DETECTED";

        if (isFrac && data.bounding_box) {
            drawBoundingBoxOverlay(data.bounding_box);
        } else {
            clearBoundingBoxOverlay();
        }

        const recSection = data.recommendations
            ? `<div class="section-block">
                    <div class="section-heading">Clinical Recommendations</div>
                    <div class="findings-panel">${formatClinicalParagraphs(data.recommendations)}</div>
               </div>`
            : "";

        const html = `
            <div class="status-banner ${bannerClass}">
                <div class="status-label">${statusText}</div>
                <div class="status-sub">${escapeHtml(data.model_mode || "FracAtlas VLM")}</div>
            </div>

            <div class="kpi-grid">
                <div class="kpi-card">
                    <div class="kpi-label">Classification</div>
                    <div class="kpi-value">${isFrac ? "Fracture Present" : "Normal / Intact"}</div>
                </div>
                <div class="kpi-card kpi-teal">
                    <div class="kpi-label">Model Confidence</div>
                    <div class="kpi-value">${confPct}</div>
                    <div class="conf-track"><div class="conf-fill" style="width:${confNum.toFixed(1)}%"></div></div>
                </div>
                <div class="kpi-card kpi-amber">
                    <div class="kpi-label">Fracture Site / Localization</div>
                    <div class="kpi-value">${escapeHtml(locText)}</div>
                </div>
            </div>

            <div class="section-block">
                <div class="section-heading">Radiological Findings</div>
                <div class="findings-panel">${formatClinicalParagraphs(data.findings)}</div>
            </div>

            <div class="section-block">
                <div class="section-heading">Diagnostic Impression</div>
                <div class="impression-box">${escapeHtml(data.impression)}</div>
            </div>

            ${recSection}
        `;

        document.getElementById('diagPlaceholder').style.display = 'none';
        const contentEl = document.getElementById('diagContent');
        contentEl.innerHTML = html;
        contentEl.style.display = 'block';
    }

    async function runDiagnosis() {
        if (!currentImagePath && !currentImageBase64) {
            alert("Please select or upload an X-ray image first.");
            return;
        }

        switchTab('diag');
        const btn = document.getElementById('btnDiagnose');
        btn.disabled = true;
        document.getElementById('diagContent').style.display = 'none';
        document.getElementById('diagPlaceholder').style.display = 'block';
        document.getElementById('diagPlaceholder').textContent = "Running diagnostic analysis on radiograph...";
        showLoadingModal('Analyzing Musculoskeletal Radiograph', 'Structuring clinical findings & diagnostic impression...');

        try {
            const res = await fetch('/api/diagnose', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(buildImagePayload())
            });
            const data = await res.json();
            setLoadingStage(3);

            if (data.error) {
                document.getElementById('diagPlaceholder').textContent = "Error: " + data.error;
                return;
            }
            renderDiagnosisResult(data);
        } finally {
            btn.disabled = false;
            hideLoadingModal();
        }
    }

    async function generateReport() {
        if (!currentImagePath && !currentImageBase64) {
            alert("Please select or upload an X-ray image first.");
            return;
        }

        switchTab('report');
        const btn = document.getElementById('btnReport');
        btn.disabled = true;
        document.getElementById('reportContent').style.display = 'none';
        document.getElementById('reportPlaceholder').style.display = 'block';
        document.getElementById('reportPlaceholder').textContent = "Generating structured clinical radiology report and PDF...";
        showLoadingModal('Generating Clinical Radiology Report', 'Formatting structured PDF & TXT radiology report...');

        try {
            const res = await fetch('/api/report', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(buildImagePayload())
            });
            const data = await res.json();
            setLoadingStage(3);

            if (data.error || !data.report_data) {
                document.getElementById('reportPlaceholder').textContent = "Error: " + (data.error || "Unable to generate report.");
                return;
            }

            const r = data.report_data;
            if (r.fracture_detected && r.bounding_box && r.bounding_box.startsWith('[')) {
                drawBoundingBoxOverlay(r.bounding_box);
            } else {
                clearBoundingBoxOverlay();
            }
            const bannerClass = r.fracture_detected ? "status-positive" : "status-negative";
            const pdfBtn = data.pdf_filename
                ? `<a class="btn-link btn-teal" href="/api/download/${encodeURIComponent(data.pdf_filename)}">Download PDF</a>`
                : "";
            const txtBtn = data.txt_filename
                ? `<a class="btn-link btn-outline" href="/api/download/${encodeURIComponent(data.txt_filename)}">Download TXT</a>`
                : "";

            const html = `
                <div class="report-toolbar">
                    <span style="font-size:12.5px; color:#334155;">Structured clinical document generated for <strong>${escapeHtml(r.image_source)}</strong></span>
                    <div class="report-actions">
                        <button class="btn-outline" onclick="window.print()">Print / Save PDF</button>
                        ${txtBtn}
                        ${pdfBtn}
                    </div>
                </div>

                <div class="report-sheet">
                    <div class="report-sheet-header">
                        <div>
                            <div class="report-dept">${escapeHtml(r.department)}</div>
                            <div class="report-doc-title">${escapeHtml(r.title)} — FracAtlas Multimodal VLM</div>
                        </div>
                        <div class="report-status-pill">${escapeHtml(r.status)}</div>
                    </div>

                    <div class="report-body">
                        <table class="meta-table">
                            <tr>
                                <th>Patient ID</th><td>${escapeHtml(r.patient_id)}</td>
                                <th>Study Date</th><td>${escapeHtml(r.study_date)}</td>
                            </tr>
                            <tr>
                                <th>Accession No.</th><td>${escapeHtml(r.accession)}</td>
                                <th>Modality</th><td>${escapeHtml(r.modality)}</td>
                            </tr>
                            <tr>
                                <th>Image Source</th><td>${escapeHtml(r.image_source)}</td>
                                <th>Engine</th><td>${escapeHtml(r.model_mode)}</td>
                            </tr>
                        </table>

                        <div class="status-banner ${bannerClass}">
                            <div class="status-label">${escapeHtml(r.status_label)}</div>
                            <div class="status-sub">Confidence: ${escapeHtml(r.confidence_pct)}% &nbsp;|&nbsp; Coordinates: ${escapeHtml(r.bounding_box)}</div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Clinical Indication</div>
                            <div class="report-sec-content"><p>${escapeHtml(r.clinical_indication)}</p></div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Technique</div>
                            <div class="report-sec-content"><p>${escapeHtml(r.technique)}</p></div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Radiological Findings</div>
                            <div class="report-sec-content">${formatClinicalParagraphs(r.findings)}</div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Localization</div>
                            <div class="report-sec-content"><p>${escapeHtml(r.localization)}</p></div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Impression</div>
                            <div class="impression-box">${escapeHtml(r.impression)}</div>
                        </div>

                        <div class="report-sec">
                            <div class="report-sec-title">Clinical Recommendations</div>
                            <div class="report-sec-content"><p>${escapeHtml(r.recommendations)}</p></div>
                        </div>

                        <div class="report-footer">
                            <strong>Verification &amp; Disclaimer:</strong> ${escapeHtml(r.disclaimer)}
                        </div>
                    </div>
                </div>
            `;

            document.getElementById('reportPlaceholder').style.display = 'none';
            const contentEl = document.getElementById('reportContent');
            contentEl.innerHTML = html;
            contentEl.style.display = 'block';
        } finally {
            btn.disabled = false;
            hideLoadingModal();
        }
    }

    function clearVQAChat() {
        vqaHistory = [];
        const thread = document.getElementById('vqaThread');
        if (thread) {
            thread.innerHTML = '<div class="vqa-empty">Ask a question above or click a quick question chip to start a grounded conversation about this X-ray.</div>';
        }
    }

    function formatChatReply(text) {
        if (!text) return "<p></p>";
        const lines = String(text)
            .replace(/\*\*(.*?)\*\*/g, "$1")
            .split(/\n+/)
            .map(l => l.trim())
            .filter(Boolean);

        let html = "";
        let inList = false;

        for (const line of lines) {
            const bulletMatch = line.match(/^(?:[-•*]|\d+\.)\s+(.+)$/);
            if (bulletMatch) {
                if (!inList) {
                    html += "<ul>";
                    inList = true;
                }
                const itemText = bulletMatch[1];
                const termSplit = itemText.match(/^([^:]{2,45}):\s*(.+)$/);
                if (termSplit) {
                    html += `<li><strong>${escapeHtml(termSplit[1])}:</strong> ${escapeHtml(termSplit[2])}</li>`;
                } else {
                    html += `<li>${escapeHtml(itemText)}</li>`;
                }
                continue;
            }
            if (inList) {
                html += "</ul>";
                inList = false;
            }
            const secMatch = line.match(/^(Summary|Medical Terms Explained|What This Means(?:\s*&\s*Next Steps)?|Next Steps|Clinical Guidance):\s*(.*)$/i);
            if (secMatch) {
                html += `<span class="vqa-sec-label">${escapeHtml(secMatch[1])}</span>`;
                if (secMatch[2]) {
                    html += `<p>${escapeHtml(secMatch[2])}</p>`;
                }
            } else {
                html += `<p>${escapeHtml(line)}</p>`;
            }
        }
        if (inList) html += "</ul>";
        return html;
    }

    function renderVQAThread() {
        const thread = document.getElementById('vqaThread');
        if (!vqaHistory.length) {
            clearVQAChat();
            return;
        }
        thread.innerHTML = vqaHistory.map(m => {
            const isUser = m.role === 'user';
            const cls = isUser ? 'vqa-msg vqa-msg-user' : 'vqa-msg vqa-msg-ai';
            const timeTag = m.elapsed_s ? ` • ${m.elapsed_s}s` : '';
            const roleLabel = isUser ? 'You' : `AI Orthopedic Assistant${timeTag}`;
            const srcHtml = (!isUser && Array.isArray(m.sources) && m.sources.length)
                ? `<div class="vqa-sources"><strong>Book Sources:</strong> ${m.sources.map(s => `<span class="vqa-src-pill">${escapeHtml(s)}</span>`).join('')}</div>`
                : '';
            const body = isUser
                ? `<div class="vqa-msg-body"><p>${escapeHtml(m.content)}</p></div>`
                : `<div class="vqa-msg-body">${formatChatReply(m.content)}${srcHtml}</div>`;
            return `<div class="${cls}"><div class="vqa-msg-role">${roleLabel}</div>${body}</div>`;
        }).join('');
        thread.scrollTop = thread.scrollHeight;
    }

    function askQuickQuestion(text) {
        document.getElementById('vqaInput').value = text;
        sendVQA();
    }

    async function sendVQA() {
        if (!currentImagePath && !currentImageBase64) {
            alert("Please select or upload an X-ray image first.");
            return;
        }
        const inputEl = document.getElementById('vqaInput');
        const btn = document.getElementById('btnVqaAsk');
        const statusEl = document.getElementById('vqaStatusBar');
        const q = inputEl.value.trim();
        if (!q) return;

        const priorHistory = vqaHistory.slice(-6);
        vqaHistory.push({ role: 'user', content: q });
        inputEl.value = '';
        renderVQAThread();

        btn.disabled = true;
        inputEl.disabled = true;
        const startMs = Date.now();
        statusEl.style.display = 'block';
        statusEl.textContent = 'Analyzing radiograph & generating response (00:00)...';
        if (vqaTimerId) clearInterval(vqaTimerId);
        vqaTimerId = setInterval(() => {
            const sec = Math.floor((Date.now() - startMs) / 1000);
            const ss = String(sec % 60).padStart(2, '0');
            const mm = String(Math.floor(sec / 60)).padStart(2, '0');
            statusEl.textContent = `Analyzing radiograph & generating response (${mm}:${ss})...`;
        }, 500);

        try {
            const res = await fetch('/api/vqa', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(buildImagePayload({ question: q, history: priorHistory }))
            });
            const data = await res.json();
            const reply = data.answer || ('Error: ' + (data.error || 'Unable to answer question.'));
            if (data.diagnosis && document.getElementById('diagContent').style.display === 'none') {
                renderDiagnosisResult(data.diagnosis);
            }
            vqaHistory.push({
                role: 'assistant',
                content: reply,
                sources: data.sources || [],
                elapsed_s: data.elapsed_s || null
            });
            renderVQAThread();
        } catch (err) {
            vqaHistory.push({ role: 'assistant', content: 'Error: ' + err.message });
            renderVQAThread();
        } finally {
            if (vqaTimerId) {
                clearInterval(vqaTimerId);
                vqaTimerId = null;
            }
            statusEl.style.display = 'none';
            btn.disabled = false;
            inputEl.disabled = false;
            inputEl.focus();
        }
    }

    document.addEventListener('DOMContentLoaded', function() {
        loadEngineStatus();
        loadSamples();
    });
</script>

</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="FracAtlas Clinical Diagnostic Workstation Server")
    parser.add_argument("--port", type=int, default=7860, help="Port (default: 7860)")
    args = parser.parse_args()

    print(f"\n[FracAtlas Workstation] Running at: http://localhost:{args.port}\n")
    server = HTTPServer(("", args.port), SimpleAppHandler)
    server.serve_forever()


if __name__ == "__main__":
    main()
