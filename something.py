"""
GenAI Documentation Generator - Enhanced Streamlit Application
- Button-based generate flow (no ctrl+enter)
- Single-page update after clicking "Generate Report"
- Fixed .pt loading (uses torch.load)
- Fixed Word download (persist doc bytes in st.session_state)
"""

import streamlit as st
import pickle
import os
import re
import numpy as np
from collections import defaultdict, Counter
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH
import datetime
import io
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import base64
import warnings
warnings.filterwarnings('ignore')

# Configure Streamlit page
st.set_page_config(
    page_title="GenAI Doc Generator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for modern styling
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
        font-weight: 800;
    }
    .section-header {
        font-size: 1.8rem;
        color: #2c3e50;
        margin: 2rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 3px solid #3498db;
        font-weight: 600;
    }
    .metric-card {
        background: white;
        padding: 1.5rem;
        border-radius: 15px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        border-left: 5px solid #3498db;
        margin: 0.5rem 0;
    }
    .feature-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        border: 1px solid #e1e8ed;
    }
    .model-status {
        padding: 0.8rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        font-weight: 500;
    }
    .code-input {
        border: 2px dashed #3498db !important;
        border-radius: 10px;
        padding: 1rem;
    }
    .download-btn {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
        color: white !important;
        border: none !important;
        padding: 0.75rem 2rem !important;
        border-radius: 25px !important;
        font-weight: 600 !important;
    }
</style>
""", unsafe_allow_html=True)

def load_models():
    """Load trained models with enhanced handling for .pkl and .pt files"""
    models = {}
    model_status = {}

    model_paths = {
        'code_bpe': 'models/code_bpe_model.pkl',
        'doc_bpe': 'models/documentation_bpe_model.pkl',
        'code_w2v': 'models/code_word2vec.pkl',
        'doc_w2v': 'models/documentation_word2vec.pkl',
        'code_lstm': 'models/code_lstm.pt'
    }

    # Check for numpy availability - many pickled models (gensim/word2vec) require
    # numpy C extensions (numpy._core). If numpy is not importable, skip pickle
    # loads and show a clear message rather than letting unpickling raise opaque errors.
    try:
        import numpy as _np_check  # noqa: F401
        NUMPY_AVAILABLE = True
        NUMPY_IMPORT_ERROR = None
    except Exception as _np_err:
        NUMPY_AVAILABLE = False
        NUMPY_IMPORT_ERROR = str(_np_err)

    for model_name, path in model_paths.items():
        try:
            if os.path.exists(path):
                file_size = os.path.getsize(path) / (1024*1024)
                # choose loader by extension
                if path.endswith(('.pkl', '.pickle')):
                    # If NumPy isn't available, many pickles will fail due to missing
                    # compiled extensions. Avoid attempting to unpickle in that case and
                    # provide actionable guidance.
                    if not NUMPY_AVAILABLE:
                        models[model_name] = None
                        model_status[model_name] = {
                            'status': f'numpy_missing: {NUMPY_IMPORT_ERROR}. Install numpy (e.g. `pip install numpy`).',
                            'size': f"{file_size:.1f}MB",
                            'color': 'red'
                        }
                    else:
                        with open(path, 'rb') as f:
                            model_data = pickle.load(f)
                        models[model_name] = model_data
                        model_status[model_name] = {'status': 'loaded (.pkl)', 'size': f"{file_size:.1f}MB", 'color': 'green'}
                elif path.endswith(('.pt', '.pth')):
                    # use torch.load for PyTorch files to avoid pickle errors
                    try:
                        import torch
                        model_data = torch.load(path, map_location='cpu')
                        models[model_name] = model_data
                        model_status[model_name] = {'status': 'loaded (.pt)', 'size': f"{file_size:.1f}MB", 'color': 'green'}
                    except Exception as e:
                        # torch may not be installed or model incompatible
                        models[model_name] = None
                        model_status[model_name] = {
                            'status': f'error_loading_torch: {str(e)[:80]}',
                            'size': f"{file_size:.1f}MB",
                            'color': 'red'
                        }
                else:
                    # fallback to try pickle (best-effort)
                    try:
                        with open(path, 'rb') as f:
                            model_data = pickle.load(f)
                        models[model_name] = model_data
                        model_status[model_name] = {'status': 'loaded (fallback)', 'size': f"{file_size:.1f}MB", 'color': 'green'}
                    except Exception as e:
                        models[model_name] = None
                        model_status[model_name] = {'status': f'unknown_format_error: {str(e)[:60]}', 'size': f"{file_size:.1f}MB", 'color': 'red'}
            else:
                model_status[model_name] = {'status': 'not_found', 'size': 'N/A', 'color': 'red'}
                models[model_name] = None
        except Exception as e:
            models[model_name] = None
            model_status[model_name] = {'status': f'error: {str(e)[:80]}', 'size': 'N/A', 'color': 'red'}

    return models, model_status

# Enhanced model classes (same as before, but with better error handling)
class BPETokenizer:
    def __init__(self, model_data):
        self.vocab = model_data.get('vocab', {}) if model_data else {}
        self.merges = model_data.get('merges', []) if model_data else []
        self.trained = model_data.get('trained', False) if model_data else False

    def tokenize(self, text):
        if not self.trained:
            return text.split()
        # Simplified tokenization for demo
        return re.findall(r'\b\w+\b|[^\w\s]', text.lower())

class Word2VecModel:
    def __init__(self, model_data):
        self.vocab = model_data.get('vocab', {}) if model_data else {}
        self.vector_size = model_data.get('vector_size', 100) if model_data else 100
        self.trained = model_data.get('trained', False) if model_data else False

    def most_similar(self, word, topn=5):
        if not self.trained or word not in self.vocab:
            return []
        similar_words = ['function', 'method', 'class', 'object', 'variable']
        return [(w, 0.8 - i*0.1) for i, w in enumerate(similar_words[:topn])]

def analyze_code_structure(code):
    """Enhanced code analysis with detailed metrics"""
    analysis = {
        'functions': [],
        'classes': [],
        'imports': [],
        'variables': [],
        'complexity_score': 0,
        'lines_of_code': len(code.split('\n')),
        'docstrings': [],
        'metrics': {}
    }

    lines = code.split('\n')

    for i, line in enumerate(lines, 1):
        line_stripped = line.strip()

        # Function definitions
        if line_stripped.startswith('def '):
            func_match = re.search(r'def\s+(\w+)\s*\((.*?)\)', line_stripped)
            if func_match:
                analysis['functions'].append({
                    'name': func_match.group(1),
                    'parameters': [p.strip() for p in func_match.group(2).split(',') if p.strip()],
                    'line_number': i,
                    'line': line_stripped
                })

        # Class definitions
        elif line_stripped.startswith('class '):
            class_match = re.search(r'class\s+(\w+)', line_stripped)
            if class_match:
                analysis['classes'].append({
                    'name': class_match.group(1),
                    'line_number': i,
                    'line': line_stripped
                })

        # Import statements
        elif line_stripped.startswith(('import ', 'from ')):
            analysis['imports'].append({'line': line_stripped, 'line_number': i})

        # Docstrings
        if '"""' in line_stripped or "'''" in line_stripped:
            analysis['docstrings'].append({'line': line_stripped, 'line_number': i})

    # Enhanced complexity metrics
    complexity_indicators = {
        'conditionals': ['if', 'elif', 'else'],
        'loops': ['for', 'while'],
        'exceptions': ['try', 'except', 'finally'],
        'context_managers': ['with'],
        'comprehensions': [' for ', ' in ']
    }

    for category, indicators in complexity_indicators.items():
        analysis['metrics'][f'{category}_count'] = sum(
            code.lower().count(indicator) for indicator in indicators
        )

    analysis['complexity_score'] = sum(analysis['metrics'].values())

    return analysis

def create_complexity_radar(analysis):
    """Create a radar chart for code complexity"""
    metrics = analysis['metrics']
    categories = ['Conditionals', 'Loops', 'Exceptions', 'Context Mgrs']
    values = [
        metrics.get('conditionals_count', 0),
        metrics.get('loops_count', 0),
        metrics.get('exceptions_count', 0),
        metrics.get('context_managers_count', 0)
    ]

    # ensure at least 1 in range if all zeros
    max_range = max(values) + 1 if max(values) > 0 else 1

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values + [values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        fillcolor='rgba(52, 152, 219, 0.3)',
        line=dict(color='rgba(52, 152, 219, 0.8)'),
        name='Complexity Metrics'
    ))

    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, max_range]
            )),
        showlegend=False,
        height=300,
        margin=dict(l=50, r=50, t=50, b=50)
    )

    return fig

def create_function_breakdown(analysis):
    """Create a pie chart for function analysis"""
    if not analysis['functions']:
        return None

    func_params = [len(func['parameters']) for func in analysis['functions']]
    param_counts = {
        'No params': len([p for p in func_params if p == 0]),
        '1-2 params': len([p for p in func_params if 1 <= p <= 2]),
        '3-5 params': len([p for p in func_params if 3 <= p <= 5]),
        '6+ params': len([p for p in func_params if p >= 6])
    }

    fig = px.pie(
        values=list(param_counts.values()),
        names=list(param_counts.keys()),
        title="Function Parameter Distribution",
        color_discrete_sequence=px.colors.qualitative.Set3
    )

    fig.update_layout(height=300, showlegend=True)
    return fig

def generate_documentation_content(code, analysis, models):
    """Generate enhanced documentation content"""
    doc_content = {
        'title': 'AI-Generated Code Documentation',
        'overview': '',
        'functions': [],
        'classes': [],
        'technical_details': {},
        'recommendations': []
    }

    func_count = len(analysis['functions'])
    class_count = len(analysis['classes'])
    complexity = analysis['complexity_score']

    if class_count > 0:
        code_type = "Object-Oriented"
        focus = "class-based architecture"
    elif func_count > 3:
        code_type = "Procedural"
        focus = "functional decomposition"
    else:
        code_type = "Script"
        focus = "sequential execution"

    complexity_level = 'High' if complexity > 15 else 'Moderate' if complexity > 8 else 'Low'

    doc_content['overview'] = f"""
## 📋 Code Overview

This {code_type.lower()} module demonstrates {focus} with {func_count} function(s) and {class_count} class(es).

*Key Characteristics:*
- *Type*: {code_type} Programming
- *Size*: {analysis['lines_of_code']} lines of code
- *Complexity*: {complexity_level} (Score: {complexity})
- *Dependencies*: {len(analysis['imports'])} import statements

*Architecture*: The code follows a {focus} pattern with {'good separation of concerns' if class_count > 0 else 'functional organization'}.
"""

    for func in analysis['functions']:
        param_count = len(func['parameters'])
        name_lower = func['name'].lower()
        if any(prefix in name_lower for prefix in ['get_', 'fetch_', 'retrieve_']):
            desc = f"Retrieves data or information"
        elif any(prefix in name_lower for prefix in ['set_', 'update_', 'modify_']):
            desc = f"Modifies state or updates data"
        elif any(prefix in name_lower for prefix in ['is_', 'has_', 'can_', 'should_']):
            desc = f"Boolean check or validation"
        elif any(prefix in name_lower for prefix in ['create_', 'make_', 'build_']):
            desc = f"Factory method creating new instances"
        elif any(prefix in name_lower for prefix in ['handle_', 'process_', 'execute_']):
            desc = f"Processes data or handles operations"
        else:
            desc = f"Performs operations related to {func['name']}"

        similar_concepts = []
        if 'code_w2v' in models and models.get('code_w2v'):
            w2v_model = Word2VecModel(models['code_w2v'])
            similar = w2v_model.most_similar(func['name'])
            similar_concepts = [word for word, score in similar if score > 0.5]

        func_doc = {
            'name': func['name'],
            'description': desc,
            'parameters': func['parameters'],
            'line_number': func['line_number'],
            'parameter_count': param_count,
            'similar_concepts': similar_concepts,
            'complexity_hint': 'High' if param_count > 3 else 'Moderate' if param_count > 1 else 'Low'
        }

        doc_content['functions'].append(func_doc)

    if complexity > 20:
        doc_content['recommendations'].append("🔴 Consider refactoring complex functions into smaller, single-purpose methods")
    if any(len(func['parameters']) > 5 for func in analysis['functions']):
        doc_content['recommendations'].append("🟡 Functions with many parameters might benefit from parameter objects")
    if len(analysis['imports']) > 10:
        doc_content['recommendations'].append("🔵 Review imports for unused dependencies")
    if not analysis['docstrings']:
        doc_content['recommendations'].append("🟢 Add docstrings to improve code documentation")

    return doc_content

###########################
# Streamlit UI - Main
###########################

def make_docx_bytes(doc_content):
    """Create a .docx in-memory and return bytes"""
    doc = Document()
    doc.add_heading(doc_content.get('title', 'Documentation'), 0)

    # Add overview (strip markdown markers)
    overview = doc_content.get('overview', '')
    overview_plain = re.sub(r'[#>*`]', '', overview).strip()
    for para in overview_plain.split('\n\n'):
        if para.strip():
            doc.add_paragraph(para.strip())

    if doc_content.get('functions'):
        doc.add_heading('Functions', level=1)
        for func in doc_content['functions']:
            doc.add_heading(func['name'], level=2)
            doc.add_paragraph(f"Description: {func['description']}")
            params = func.get('parameters', [])
            if params:
                doc.add_paragraph("Parameters:")
                for p in params:
                    doc.add_paragraph(f" - {p}", style='List Bullet')

    if doc_content.get('recommendations'):
        doc.add_heading('Recommendations', level=1)
        for rec in doc_content['recommendations']:
            doc.add_paragraph(rec)

    # save to bytes
    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.getvalue()

def main():
    st.markdown('<h1 class="main-header">🤖 GenAI Documentation Generator</h1>', unsafe_allow_html=True)
    st.markdown("<div style='text-align: center; color: #7f8c8d; margin-bottom: 2rem;'><h3>Transform Python code into professional documentation using AI-powered analysis</h3></div>", unsafe_allow_html=True)

    # Load models (once per run)
    with st.spinner("🔄 Loading AI models..."):
        models, model_status = load_models()

    # Sidebar model dashboard
    with st.sidebar:
        st.markdown("## 🛠 Model Dashboard")
        loaded_models = sum(1 for status in model_status.values() if status['color'] == 'green')
        total_models = len(model_status)
        col1, col2 = st.columns(2)
        with col1:
            st.metric("Models Ready", loaded_models)
        with col2:
            st.metric("Total Models", total_models)

        st.markdown("### Model Status")
        for model_name, status_info in model_status.items():
            color = "🟢" if status_info['color'] == 'green' else "🔴"
            st.write(f"{color} *{model_name}*: {status_info['status']} ({status_info['size']})")

        st.markdown("### 🚀 Features")
        features = [
            "AI-powered code analysis",
            "Complexity visualization",
            "Smart documentation generation",
            "Export to Word format",
            "Code quality recommendations"
        ]
        for feature in features:
            st.write(f"✅ {feature}")

    # Input form (prevents rerun until submit)
    st.markdown('<h2 class="section-header">Code Input</h2>', unsafe_allow_html=True)
    with st.form(key="code_form"):
        input_method = st.radio("Choose input method:", ["📋 Paste Code", "📁 Upload File"], horizontal=True)
        code_input = ""
        if input_method == "📋 Paste Code":
            code_input = st.text_area(
                "Paste your Python code:",
                height=360,
                placeholder="""def calculate_statistics(data):
    \"\"\"Calculate mean and standard deviation of data.\"\"\" 
    mean = sum(data) / len(data)
    variance = sum((x - mean) ** 2 for x in data) / len(data)
    std_dev = variance ** 0.5
    return mean, std_dev""",
                label_visibility="collapsed"
            )
        else:
            uploaded_file = st.file_uploader("Upload Python file", type=['py', 'txt'])
            if uploaded_file is not None:
                code_input = str(uploaded_file.read(), "utf-8")
                st.success(f"✅ File uploaded successfully! ({len(code_input)} characters)")


        include_recommendations = st.checkbox("Include Recommendations", value=True)
        submit = st.form_submit_button(label="🚀 Generate Report")

    # If submitted -> analyze, generate, and persist results in session_state
    if submit:
        code = code_input or ""
        if not code.strip():
            st.warning("Please paste or upload some Python code before generating.")
        else:
            # analyze
            with st.spinner("🔍 Analyzing code structure..."):
                analysis = analyze_code_structure(code)
                doc_content = generate_documentation_content(code, analysis, models)

                # store into session for subsequent reruns / download
                st.session_state['generated'] = True
                st.session_state['code'] = code
                st.session_state['analysis'] = analysis
                st.session_state['doc_content'] = doc_content

                # create docx bytes and save
                try:
                    doc_bytes = make_docx_bytes(doc_content)
                    st.session_state['doc_bytes'] = doc_bytes
                    st.session_state['doc_name'] = f"documentation_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.docx"
                except Exception as e:
                    st.error(f"Error creating Word document: {e}")
                    st.session_state['doc_bytes'] = None
                    st.session_state['doc_name'] = None

                st.success("✅ Report generated — scroll down to view results and download the Word document.")

    # If generation already done previously (in session), show the results
    if st.session_state.get('generated'):
        code = st.session_state.get('code', '')
        analysis = st.session_state.get('analysis', {})
        doc_content = st.session_state.get('doc_content', {})

        st.markdown('<h2 class="section-header">Analysis & Documentation</h2>', unsafe_allow_html=True)

        # Top metrics row
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"""<div class="metric-card"><h3>📏 LOC</h3><h2>{analysis.get('lines_of_code', 0)}</h2><p>Lines of Code</p></div>""", unsafe_allow_html=True)
        with col2:
            st.markdown(f"""<div class="metric-card"><h3>⚡ Functions</h3><h2>{len(analysis.get('functions', []))}</h2><p>Total Functions</p></div>""", unsafe_allow_html=True)
        with col3:
            st.markdown(f"""<div class="metric-card"><h3>🏗 Classes</h3><h2>{len(analysis.get('classes', []))}</h2><p>Total Classes</p></div>""", unsafe_allow_html=True)
        with col4:
            complexity = analysis.get('complexity_score', 0)
            complexity_color = "🔴" if complexity > 15 else "🟡" if complexity > 8 else "🟢"
            st.markdown(f"""<div class="metric-card"><h3>{complexity_color} Complexity</h3><h2>{complexity}</h2><p>Cyclomatic Score</p></div>""", unsafe_allow_html=True)

        # Visuals
        c1, c2 = st.columns(2)
        with c1:
            try:
                radar_fig = create_complexity_radar(analysis)
                st.plotly_chart(radar_fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not render radar chart: {e}")
        with c2:
            try:
                pie_fig = create_function_breakdown(analysis)
                if pie_fig:
                    st.plotly_chart(pie_fig, use_container_width=True)
            except Exception as e:
                st.warning(f"Could not render pie chart: {e}")

        # Functions details
        # Detailed analysis sections
        if analysis['functions']:
            st.markdown("### 🔧 Functions Analysis")
            for func in analysis['functions']:
                st.markdown(f"{func['name']}** (Line {func['line_number']})")
                st.write(f"*Parameters:* {', '.join(func['parameters']) if func['parameters'] else 'None'}")
                st.write(f"*Parameter Count:* {len(func['parameters'])}")
                complexity = "High" if len(func['parameters']) > 3 else "Moderate" if len(func['parameters']) > 1 else "Low"
                st.metric("Complexity", complexity)
                st.markdown("---")



        # Classes details
        if analysis.get('classes'):
            st.markdown("### 🏛 Classes Analysis")
            for cls in analysis['classes']:
                st.info(f"{cls['name']}** (Line {cls['line_number']}) — {cls['line']}")

        # Display documentation preview
        st.markdown("### 📋 Documentation Preview")

        # Overview
        st.markdown(doc_content['overview'])

        # Functions documentation (no expanders now)
        if doc_content['functions']:
            st.markdown("### 🔧 Functions Documentation")
            for func in doc_content['functions']:
                st.markdown(f"{func['name']}")
                st.write(f"*Description:* {func['description']}")
                st.write(f"*Parameters:* {func['parameter_count']}")
                if func['similar_concepts']:
                    st.write(f"*Related Concepts:* {', '.join(func['similar_concepts'])}")
                st.markdown("---")

        # Recommendations (inline, no expanders)
        if doc_content['recommendations'] and include_recommendations:
            st.markdown("### 💡 AI Recommendations")
            for rec in doc_content['recommendations']:
                st.write(rec)

        # Show code snippet
        st.markdown("---")
        st.markdown("### 🧾 Source Code")
        st.code(code, language='python')

        # Download button (persisted)
        st.markdown("---")
        st.markdown("### 📥 Export Documentation")
        if st.session_state.get('doc_bytes'):
            st.download_button(
                label="⬇ Download Document",
                data=st.session_state['doc_bytes'],
                file_name=st.session_state.get('doc_name', 'documentation.docx'),
                mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                use_container_width=True
            )
        else:
            st.error("Word document not available (error during creation).")

if __name__ == "__main__":
    main()