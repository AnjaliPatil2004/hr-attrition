import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.4rem; font-weight: 800;
        background: linear-gradient(90deg, #4F46E5, #7C3AED);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .sub-header { color: #6B7280; font-size: 1rem; margin-bottom: 1.5rem; }
    .metric-card {
        background: #F9FAFB; border: 1px solid #E5E7EB;
        border-radius: 12px; padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-card h3 { font-size: 2rem; margin: 0; color: #4F46E5; }
    .metric-card p  { margin: 0; color: #6B7280; font-size: 0.85rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
        font-weight: 600;
    }
    .section-title {
        font-size: 1.25rem; font-weight: 700;
        color: #1F2937; margin: 1.2rem 0 0.6rem;
        border-left: 4px solid #4F46E5; padding-left: 0.6rem;
    }
</style>
""", unsafe_allow_html=True)

# ── Helpers ───────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_and_preprocess(df_raw):
    df = df_raw.copy()
    df.drop(columns=[c for c in ['EmployeeCount','EmployeeNumber','Over18','StandardHours'] if c in df.columns],
            inplace=True)
    df.ffill(inplace=True)
    df.drop_duplicates(inplace=True)
    return df

@st.cache_resource(show_spinner=False)
def train_models(df):
    le = LabelEncoder()
    df_enc = df.copy()
    for col in df_enc.select_dtypes(include='object').columns:
        df_enc[col] = le.fit_transform(df_enc[col])

    X = df_enc.drop('Attrition', axis=1)
    y = df_enc['Attrition']
    feature_names = X.columns.tolist()

    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)

    sm = SMOTE(random_state=42)
    X_res, y_res = sm.fit_resample(X_sc, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_res, y_res, test_size=0.2, random_state=42)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree":       DecisionTreeClassifier(random_state=42),
        "Random Forest":       RandomForestClassifier(random_state=42),
    }

    results = {}
    for name, m in models.items():
        m.fit(X_train, y_train)
        y_pred = m.predict(X_test)
        cv = cross_val_score(m, X_res, y_res, cv=5).mean()
        results[name] = {
            "model":     m,
            "accuracy":  accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred),
            "recall":    recall_score(y_test, y_pred),
            "f1":        f1_score(y_test, y_pred),
            "cm":        confusion_matrix(y_test, y_pred),
            "cv_score":  cv,
        }

    # Grid search on RF
    param_grid = {'n_estimators': [50, 100], 'max_depth': [None, 10, 20]}
    grid = GridSearchCV(RandomForestClassifier(random_state=42), param_grid, cv=3, n_jobs=-1)
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    y_pred_b = best.predict(X_test)
    results["Best RF (GridSearch)"] = {
        "model":     best,
        "accuracy":  accuracy_score(y_test, y_pred_b),
        "precision": precision_score(y_test, y_pred_b),
        "recall":    recall_score(y_test, y_pred_b),
        "f1":        f1_score(y_test, y_pred_b),
        "cm":        confusion_matrix(y_test, y_pred_b),
        "cv_score":  cross_val_score(best, X_res, y_res, cv=5).mean(),
    }

    return results, scaler, le, feature_names, X_test, y_test, df_enc

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/000000/organization.png", width=60)
    st.markdown("## HR Attrition Predictor")
    st.markdown("Upload your IBM HR Analytics CSV to get started.")
    uploaded = st.file_uploader("📂 Upload CSV", type=["csv"])
    st.markdown("---")
    st.markdown("**About**")
    st.markdown(
        "This app trains 3 ML models on HR data to predict employee "
        "attrition, visualise key patterns and allow interactive predictions."
    )
    st.markdown("Built with ❤️ using Streamlit & Scikit-learn")

# ── Main ───────────────────────────────────────────────────────────────────────
st.markdown('<p class="main-header">👥 HR Attrition Predictor</p>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Machine-learning powered employee attrition analysis & prediction</p>',
            unsafe_allow_html=True)

if uploaded is None:
    st.info("👈  Upload a CSV file from the sidebar to begin. "
            "Works with the IBM HR Analytics dataset (WA_Fn-UseC_-HR-Employee-Attrition.csv).")
    st.stop()

# ── Load data ─────────────────────────────────────────────────────────────────
df_raw = pd.read_csv(uploaded)
df = load_and_preprocess(df_raw)

if 'Attrition' not in df.columns:
    st.error("The CSV must contain an **Attrition** column.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Overview", "📈 EDA", "🤖 Model Training", "🔮 Predict"])

# ──────────────────────────────────────────────────────────────────────────────
# TAB 1 – DATA OVERVIEW
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    attrition_rate = (df['Attrition'].value_counts(normalize=True).get('Yes',
                       df['Attrition'].value_counts(normalize=True).get(1, 0)) * 100)
    with c1:
        st.markdown(f'<div class="metric-card"><h3>{len(df):,}</h3><p>Total Employees</p></div>',
                    unsafe_allow_html=True)
    with c2:
        yes_count = (df['Attrition'] == 'Yes').sum() or (df['Attrition'] == 1).sum()
        st.markdown(f'<div class="metric-card"><h3>{yes_count}</h3><p>Left Company</p></div>',
                    unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-card"><h3>{df.shape[1]}</h3><p>Features</p></div>',
                    unsafe_allow_html=True)
    with c4:
        st.markdown(f'<div class="metric-card"><h3>{attrition_rate:.1f}%</h3><p>Attrition Rate</p></div>',
                    unsafe_allow_html=True)

    st.markdown('<p class="section-title">Raw Data Preview</p>', unsafe_allow_html=True)
    st.dataframe(df.head(20), use_container_width=True)

    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown('<p class="section-title">Data Types</p>', unsafe_allow_html=True)
        dtypes_df = pd.DataFrame(df.dtypes, columns=['dtype']).reset_index()
        dtypes_df.columns = ['Column', 'Type']
        st.dataframe(dtypes_df, use_container_width=True, height=300)
    with col_r:
        st.markdown('<p class="section-title">Missing Values</p>', unsafe_allow_html=True)
        missing = df.isnull().sum()
        missing_df = pd.DataFrame({'Column': missing.index, 'Missing': missing.values})
        missing_df = missing_df[missing_df['Missing'] > 0]
        if missing_df.empty:
            st.success("✅ No missing values found!")
        else:
            st.dataframe(missing_df, use_container_width=True)

    st.markdown('<p class="section-title">Descriptive Statistics</p>', unsafe_allow_html=True)
    st.dataframe(df.describe(), use_container_width=True)

# ──────────────────────────────────────────────────────────────────────────────
# TAB 2 – EDA
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<p class="section-title">Attrition Distribution</p>', unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    counts = df['Attrition'].value_counts()
    colors = ['#4F46E5', '#F59E0B']
    ax.bar(counts.index.astype(str), counts.values, color=colors, edgecolor='white', width=0.5)
    ax.set_xlabel('Attrition'); ax.set_ylabel('Count')
    ax.set_title('Attrition Distribution')
    for i, v in enumerate(counts.values):
        ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
    st.pyplot(fig, use_container_width=False)
    plt.close()

    st.markdown('<p class="section-title">Monthly Income vs Attrition</p>', unsafe_allow_html=True)
    if 'MonthlyIncome' in df.columns:
        fig2, ax2 = plt.subplots(figsize=(7, 4))
        sns.boxplot(x='Attrition', y='MonthlyIncome', data=df, palette=['#4F46E5','#F59E0B'], ax=ax2)
        ax2.set_title('Monthly Income by Attrition')
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    if 'Age' in df.columns:
        st.markdown('<p class="section-title">Age vs Attrition</p>', unsafe_allow_html=True)
        fig3, ax3 = plt.subplots(figsize=(7, 4))
        sns.boxplot(x='Attrition', y='Age', data=df, palette=['#4F46E5','#F59E0B'], ax=ax3)
        ax3.set_title('Age by Attrition')
        st.pyplot(fig3, use_container_width=True)
        plt.close()

    st.markdown('<p class="section-title">Correlation Heatmap</p>', unsafe_allow_html=True)
    numeric_df = df.select_dtypes(include='number')
    if not numeric_df.empty:
        fig4, ax4 = plt.subplots(figsize=(14, 8))
        sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm',
                    linewidths=0.3, ax=ax4, annot_kws={'size': 7})
        ax4.set_title('Feature Correlation Matrix')
        st.pyplot(fig4, use_container_width=True)
        plt.close()

    st.markdown('<p class="section-title">Numerical Feature Distributions</p>', unsafe_allow_html=True)
    num_cols = df.select_dtypes(include='number').columns.tolist()
    cols_per_row = 4
    for i in range(0, min(len(num_cols), 16), cols_per_row):
        batch = num_cols[i:i+cols_per_row]
        fig5, axes = plt.subplots(1, len(batch), figsize=(4*len(batch), 3))
        if len(batch) == 1:
            axes = [axes]
        for ax, col in zip(axes, batch):
            ax.hist(df[col].dropna(), bins=20, color='#4F46E5', edgecolor='white', alpha=0.85)
            ax.set_title(col, fontsize=9)
        plt.tight_layout()
        st.pyplot(fig5, use_container_width=True)
        plt.close()

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3 – MODEL TRAINING
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    if st.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training models (SMOTE + GridSearch)… this may take ~30 seconds"):
            results, scaler, le, feature_names, X_test, y_test, df_enc = train_models(df)
            st.session_state['trained'] = True
            st.session_state['results'] = results
            st.session_state['scaler'] = scaler
            st.session_state['le'] = le
            st.session_state['feature_names'] = feature_names
            st.session_state['df_enc'] = df_enc

    if st.session_state.get('trained'):
        results = st.session_state['results']

        st.markdown('<p class="section-title">Model Comparison</p>', unsafe_allow_html=True)
        metrics_data = []
        for name, r in results.items():
            metrics_data.append({
                'Model': name,
                'Accuracy': f"{r['accuracy']:.4f}",
                'Precision': f"{r['precision']:.4f}",
                'Recall': f"{r['recall']:.4f}",
                'F1 Score': f"{r['f1']:.4f}",
                'CV Score': f"{r['cv_score']:.4f}",
            })
        metrics_df = pd.DataFrame(metrics_data)
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

        # Bar chart comparison
        st.markdown('<p class="section-title">Metric Comparison Chart</p>', unsafe_allow_html=True)
        model_names = list(results.keys())
        metric_keys = ['accuracy', 'precision', 'recall', 'f1']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1']
        x = np.arange(len(model_names))
        width = 0.18
        colors_bars = ['#4F46E5', '#7C3AED', '#10B981', '#F59E0B']
        fig6, ax6 = plt.subplots(figsize=(12, 5))
        for i, (k, label) in enumerate(zip(metric_keys, metric_labels)):
            vals = [results[m][k] for m in model_names]
            ax6.bar(x + i*width, vals, width, label=label, color=colors_bars[i])
        ax6.set_xticks(x + width*1.5)
        ax6.set_xticklabels(model_names, rotation=15, ha='right')
        ax6.set_ylim(0, 1.1); ax6.legend()
        ax6.set_title('Model Performance Comparison')
        st.pyplot(fig6, use_container_width=True)
        plt.close()

        # Confusion matrices
        st.markdown('<p class="section-title">Confusion Matrices</p>', unsafe_allow_html=True)
        cols_cm = st.columns(len(results))
        for col, (name, r) in zip(cols_cm, results.items()):
            with col:
                fig7, ax7 = plt.subplots(figsize=(3.5, 3))
                disp = ConfusionMatrixDisplay(r['cm'], display_labels=['Stay','Leave'])
                disp.plot(ax=ax7, colorbar=False, cmap='Blues')
                ax7.set_title(name, fontsize=9)
                st.pyplot(fig7, use_container_width=True)
                plt.close()

        # Feature importance (Best RF)
        best_rf = results.get("Best RF (GridSearch)", {}).get("model")
        if best_rf and hasattr(best_rf, 'feature_importances_'):
            st.markdown('<p class="section-title">Top Feature Importances (Best RF)</p>',
                        unsafe_allow_html=True)
            feat_imp = pd.Series(best_rf.feature_importances_,
                                 index=st.session_state['feature_names']).nlargest(15)
            fig8, ax8 = plt.subplots(figsize=(8, 5))
            feat_imp.sort_values().plot(kind='barh', ax=ax8, color='#4F46E5', edgecolor='white')
            ax8.set_title('Top 15 Feature Importances')
            st.pyplot(fig8, use_container_width=True)
            plt.close()
    else:
        st.info("Click **Train All Models** to start training.")

# ──────────────────────────────────────────────────────────────────────────────
# TAB 4 – PREDICT
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    if not st.session_state.get('trained'):
        st.warning("⚠️ Please train the models first (go to the **Model Training** tab).")
        st.stop()

    results      = st.session_state['results']
    scaler       = st.session_state['scaler']
    feature_names = st.session_state['feature_names']
    df_enc       = st.session_state['df_enc']

    st.markdown('<p class="section-title">Interactive Employee Attrition Prediction</p>',
                unsafe_allow_html=True)

    # Choose model
    chosen_model_name = st.selectbox("Select model for prediction", list(results.keys()))
    chosen_model = results[chosen_model_name]['model']

    # Build input widgets from feature names
    st.markdown("**Enter employee details:**")

    # Grab stats for numeric columns from df_enc for sensible defaults/ranges
    numeric_stats = df_enc[feature_names].describe()

    input_vals = {}
    cols = st.columns(3)
    for idx, feat in enumerate(feature_names):
        col = cols[idx % 3]
        with col:
            if df_enc[feat].dtype in [np.int64, np.float64]:
                mn  = float(numeric_stats[feat]['min'])
                mx  = float(numeric_stats[feat]['max'])
                med = float(numeric_stats[feat]['50%'])
                input_vals[feat] = st.slider(feat, mn, mx, med, step=1.0 if mx-mn > 5 else 0.1)
            else:
                options = sorted(df_enc[feat].unique().tolist())
                input_vals[feat] = st.selectbox(feat, options)

    if st.button("🔮 Predict Attrition", type="primary"):
        input_df = pd.DataFrame([input_vals])
        input_sc = scaler.transform(input_df)
        prediction = chosen_model.predict(input_sc)[0]
        proba = chosen_model.predict_proba(input_sc)[0] if hasattr(chosen_model, 'predict_proba') else None

        st.markdown("---")
        if prediction == 1:
            st.error("⚠️ **High Attrition Risk** — This employee is likely to leave.")
        else:
            st.success("✅ **Low Attrition Risk** — This employee is likely to stay.")

        if proba is not None:
            p_stay  = proba[0] * 100
            p_leave = proba[1] * 100
            pc1, pc2 = st.columns(2)
            with pc1:
                st.metric("Probability of Staying",  f"{p_stay:.1f}%")
            with pc2:
                st.metric("Probability of Leaving", f"{p_leave:.1f}%")

            fig_p, ax_p = plt.subplots(figsize=(4, 2.5))
            ax_p.barh(['Leave', 'Stay'], [p_leave, p_stay],
                      color=['#EF4444', '#10B981'], edgecolor='white')
            ax_p.set_xlim(0, 100)
            ax_p.set_xlabel('Probability (%)')
            ax_p.set_title(f'Prediction Confidence ({chosen_model_name})')
            for i, v in enumerate([p_leave, p_stay]):
                ax_p.text(v + 1, i, f'{v:.1f}%', va='center', fontweight='bold')
            st.pyplot(fig_p)
            plt.close()
