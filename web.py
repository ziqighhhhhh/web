# ============================================================
# Streamlit App: 表单输入 -> 使用已训练好的 RandomForest 模型预测 gastric_residue
# - 不重新训练
# - 依赖文件：rf_model.joblib + rf_meta.json（与 app.py 同目录）
# ============================================================

import os
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

import matplotlib as mpl
import matplotlib.font_manager as fm
from joblib import load

# -----------------------------
# 页面配置 + CSS 美化
# -----------------------------
st.set_page_config(page_title="胃残余量预测", layout="wide")

CUSTOM_CSS = """
<style>
.stApp { background: linear-gradient(180deg, #f6f8fb 0%, #ffffff 45%, #ffffff 100%); }

.header-wrap{
  padding: 18px 22px; border-radius: 16px; background: #fff;
  border: 1px solid rgba(15,23,42,0.08);
  box-shadow: 0 6px 22px rgba(15,23,42,0.06);
  margin-bottom: 16px;
}
.header-title{ font-size: 26px; font-weight: 900; color:#0f172a; margin:0; }
.header-sub{ font-size: 14px; color: rgba(15,23,42,0.68); margin-top: 6px; }

.card{
  padding: 16px; border-radius: 16px; background: #fff;
  border: 1px solid rgba(15,23,42,0.08);
  box-shadow: 0 6px 22px rgba(15,23,42,0.05);
}
.card h3{ margin:0 0 8px 0; font-size:16px; font-weight:900; color:#0f172a; }
.muted{ color: rgba(15,23,42,0.65); font-size:13px; }

.big-number{ font-size: 44px; font-weight: 950; color:#0f172a; line-height:1.05; }
.unit{ font-size: 14px; font-weight: 800; color: rgba(15,23,42,0.60); }

div.stButton>button{
  border-radius: 12px !important;
  padding: 10px 14px !important;
  font-weight: 900 !important;
  border: 1px solid rgba(15,23,42,0.12) !important;
  box-shadow: 0 6px 18px rgba(15,23,42,0.08) !important;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown(
    """
    <div class="header-wrap">
      <div class="header-title">胃残余量预测（已训练模型）</div>
    </div>
    """,
    unsafe_allow_html=True
)

# -----------------------------
# 中文字体（可选，不影响预测，只影响图/文字）
# -----------------------------
def setup_chinese_font():
    candidates = [
        "Microsoft YaHei", "Microsoft YaHei UI",
        "SimHei", "SimSun", "NSimSun",
        "PingFang SC", "Noto Sans CJK SC", "WenQuanYi Zen Hei"
    ]
    installed = {f.name for f in fm.fontManager.ttflist}
    chosen = None
    for name in candidates:
        if name in installed:
            chosen = name
            break
    if chosen:
        mpl.rcParams["font.sans-serif"] = [chosen]
        mpl.rcParams["axes.unicode_minus"] = False
        mpl.rcParams["pdf.fonttype"] = 42
        mpl.rcParams["ps.fonttype"] = 42
    return chosen

CN_FONT = setup_chinese_font()

# -----------------------------
# 路径：模型 + meta
# -----------------------------
MODEL_PATH = "rf_model.joblib"
META_PATH  = "rf_meta.json"

if not os.path.exists(MODEL_PATH) or not os.path.exists(META_PATH):
    st.error("未检测到模型文件/元数据文件。请确保同目录下存在：rf_model.joblib 与 rf_meta.json")
    st.stop()

# -----------------------------
# 加载模型与元数据（只加载，不训练）
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_artifacts(model_path: str, meta_path: str):
    model = load(model_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta

with st.spinner("正在加载已训练模型..."):
    model, meta = load_artifacts(MODEL_PATH, META_PATH)

TARGET = meta.get("target", "gastric_residue")

# -----------------------------
# 预处理：单样本 -> one-hot 对齐训练特征空间
# -----------------------------
def preprocess_single_input(single_dict: dict, meta: dict) -> pd.DataFrame:
    """
    single_dict: 原始特征列（未 one-hot）
    meta['feature_space']: 训练时 one-hot 后的列名集合
    """
    df_one = pd.DataFrame([single_dict])

    # 强制分类列为 category（避免 get_dummies 行为不稳定）
    for c in meta["cat_cols"]:
        if c in df_one.columns:
            df_one[c] = df_one[c].astype("category")

    X_one = pd.get_dummies(df_one, drop_first=True)
    X_one = X_one.apply(pd.to_numeric, errors="coerce").fillna(0)

    # 对齐训练特征空间
    X_one = X_one.reindex(columns=meta["feature_space"], fill_value=0)
    return X_one


# -----------------------------
# 页面顶部信息卡
# -----------------------------
left, right = st.columns([2, 1], gap="large")
with left:
    st.markdown(
        f"""
        <div class="card">
          <h3>模型已加载</h3>
          <div class="muted">
            目标变量：<b>{TARGET}</b>　
            原始特征数：<b>{len(meta["feature_cols"])}</b>　
            one-hot后特征数：<b>{len(meta["feature_space"])}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )

with right:
    st.markdown(
        f"""
        <div class="card">
          <h3>文件状态</h3>
          <div class="muted">
            模型：<b>{MODEL_PATH}</b><br/>
            元数据：<b>{META_PATH}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# 表单输入（关键字段优先，其余折叠）
# -----------------------------
st.markdown("### 填入特征并预测")

# 你可按需要自定义“优先展示字段”
PRIORITY_FEATURES = [
    "sedation_score", "age", "feeding_rate", "time_point",
    "gender", "vent_days", "nutrient_type", "prokinetic"
]
feature_cols = meta["feature_cols"]
priority = [c for c in PRIORITY_FEATURES if c in feature_cols]
others   = [c for c in feature_cols if c not in priority]

single_input = {}

def render_feature_input(col_name: str, container):
    # 分类列：用 meta 里保存的候选项
    if col_name in meta["cat_cols"]:
        choices = meta["cat_choices"].get(col_name, [])
        if not choices:
            choices = [""]
        val = container.selectbox(f"{col_name}", options=choices, index=0)
        single_input[col_name] = val
    else:
        # 数值列：用 meta 里保存的统计量设置默认值和范围
        stats = meta["num_stats"].get(col_name, {"median": 0.0, "p5": 0.0, "p95": 1.0})
        default = float(stats.get("median", 0.0))
        lo = float(stats.get("p5", default - 1.0))
        hi = float(stats.get("p95", default + 1.0))

        if not np.isfinite(lo): lo = default - 1.0
        if not np.isfinite(hi): hi = default + 1.0
        if lo == hi:
            lo, hi = default - 1.0, default + 1.0

        step = (hi - lo) / 50.0 if (hi - lo) > 0 else 0.1
        val = container.number_input(
            f"{col_name}",
            value=float(default),
            min_value=float(min(lo, hi)),
            max_value=float(max(lo, hi)),
            step=float(step)
        )
        single_input[col_name] = val


form_col, result_col = st.columns([2.2, 1], gap="large")

with form_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 1) 关键特征（建议先填）")

    if len(priority) == 0:
        st.info("未检测到预设关键特征，将直接显示全部特征。")
        priority = feature_cols
        others = []

    c1, c2, c3 = st.columns(3)
    for i, col_name in enumerate(priority):
        box = [c1, c2, c3][i % 3]
        render_feature_input(col_name, box)

    if len(others) > 0:
        with st.expander("2) 其他特征（可选，展开补充）", expanded=False):
            d1, d2, d3 = st.columns(3)
            for i, col_name in enumerate(others):
                box = [d1, d2, d3][i % 3]
                render_feature_input(col_name, box)

    st.markdown("</div>", unsafe_allow_html=True)
    predict_btn = st.button(f"预测 {TARGET}", type="primary")


with result_col:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("#### 预测结果")

    if "last_pred" not in st.session_state:
        st.session_state["last_pred"] = None

    if predict_btn:
        X_one = preprocess_single_input(single_input, meta)
        pred = float(model.predict(X_one)[0])
        st.session_state["last_pred"] = pred

    pred_value = st.session_state["last_pred"]

    if pred_value is None:
        st.markdown('<div class="muted">请填写特征后点击“预测”。</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="big-number">{pred_value:,.2f}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="unit">预测的 {TARGET}</div>', unsafe_allow_html=True)

        out_row = {**single_input, f"pred_{TARGET}": pred_value}
        out_df = pd.DataFrame([out_row])
        csv_bytes = out_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
        st.download_button(
            "下载本次预测结果（CSV）",
            data=csv_bytes,
            file_name="single_prediction.csv",
            mime="text/csv"
        )

    st.markdown("</div>", unsafe_allow_html=True)

