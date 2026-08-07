"""
pages/about.py
--------------
Redesigned about page containing comprehensive technical details, academic foundations,
literature reviews, mitigations, hyperparameter optimization details, and future scopes.
All information is presented in Sentence Case inside clean, structured cards.
"""

import streamlit as st

def render_about_page() -> None:
    """
    Render the About page contents.
    """
    st.markdown('<div class="fade-in-section">', unsafe_allow_html=True)
    

    # High-level overview card
    st.markdown(
        """
        <div class="banking-card">
            <div style="font-size: 0.95rem; font-weight: 700; color: #F8FAFC; margin-bottom: 6px;">Project Overview</div>
            <p style="margin: 0; font-size: 0.85rem; color: #94A3B8; line-height: 1.55;">
                This section documents the research context, base paper limitations, mitigations implemented in our production-ready pipeline,
                system architecture, and fintech applications. Select an expander below to view details.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    # 1. Base Research Paper & Problem Statement
    with st.expander("Base Research Paper & Problem Statement", expanded=True):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <p><strong>Research Objective:</strong> Design a reliable, reproducible, and explainable machine learning pipeline 
                to predict loan defaults on the classic German Credit dataset, addressing the critical lack of transparency in financial decision models.</p>
                <p><strong>Problem Statement:</strong> Lending institutions face asymmetric information when issuing credit. Misclassifying high-risk 
                applicants leads to direct capital write-offs (credit defaults), while misclassifying low-risk applicants results in lost revenue. 
                Developing an accurate predictive model that risk managers and regulators can inspect is a key challenge in Fintech.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 2. Literature Review & Critical Research Gaps
    with st.expander("Literature Review & Critical Research Gaps", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <p>Most published studies on credit risk classification exhibit serious algorithmic flaws:</p>
                <ul>
                    <li><strong>Methodological Data Leakage:</strong> Fitting StandardScalers and OneHotEncoders on the entire dataset prior to splitting leads to optimistic evaluation metrics.</li>
                    <li><strong>Oversampling Leakage:</strong> Applying SMOTE to the entire dataset creates synthetic samples in the test split, causing metrics to collapse during production generalisation.</li>
                    <li><strong>No Hyperparameter Search:</strong> Models are often trained with default parameters, missing performance opportunities.</li>
                    <li><strong>Transparency Gap:</strong> Opaque classifications fail to justify loan denials, in violation of GDPR/FCRA underwriting compliance.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 3. Production Pipeline Mitigations
    with st.expander("Production Pipeline Mitigations", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <ul>
                    <li><strong>Strict Split-Before-Fit Pipeline:</strong> Data splitting occurs first. Preprocessors and SMOTE are trained exclusively on the training split, preventing any leakages.</li>
                    <li><strong>RandomizedSearchCV Optimization:</strong> Leverages RandomizedSearchCV with Stratified 5-Fold Cross-Validation on ROC-AUC to search a wide range of hyperparameters.</li>
                    <li><strong>Tree-SHAP Integration:</strong> Serializes and embeds a <code>TreeExplainer</code> to calculate exact Shapley values.</li>
                    <li><strong>Domain Feature Engineering:</strong> Engineered 5 features derived from financial metrics (monthly repayment ratio, liquidity score, housing risk, etc.).</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 4. Hyperparameter Optimization & Data Leakage Analysis
    with st.expander("Hyperparameter Optimization & Data Leakage Analysis", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <p><strong>Hyperparameter Search via RandomizedSearchCV:</strong></p>
                <p>To identify the optimal configuration for our XGBoost model, we run a randomized search covering estimators, tree depth, learning rates, subsampling fractions, and class balancing factors. Stratified 5-Fold cross-validation prevents overfitting on minority classes.</p>
                <p><strong>Data Leakage Explanation:</strong></p>
                <p>If oversampling or scaling calculations ingest test data during training, the evaluation metrics represent an artificial fit. In a production pipeline, test instances must remain completely unseen. Our pipeline enforces strict split boundaries, resolving this defect.</p>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 5. System Architecture
    with st.expander("System Architecture & Implementation", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <p>The platform splits concerns between a pure backend machine learning system and a front-end presentation layer:</p>
                <ul>
                    <li><strong>Backend Training Core:</strong> Ingests the raw dataset, runs features, splits target classes, trains preprocessing transformers and SMOTE oversamplers, tunes XGBoost, serializes joblib outputs, and generates global evaluations.</li>
                    <li><strong>Frontend UI Dashboard:</strong> Loads joblib binaries, processes individual borrower parameters, runs pre-computed pipeline transformations, performs inference, and compiles custom Plotly visualizations and SHAP explanations.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 6. Technology Stack
    with st.expander("Technology Stack", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <ul>
                    <li><strong>Decision Pipeline:</strong> Python | Scikit-Learn | XGBoost | SHAP</li>
                    <li><strong>Visualization & UI:</strong> Streamlit | Plotly | Matplotlib | CSS3</li>
                    <li><strong>Data & Serialization:</strong> Pandas | NumPy | Joblib</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 7. Fintech Industrial Applications
    with st.expander("Fintech Industrial Applications", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <ul>
                    <li><strong>Automated Loan Underwriting:</strong> Offers instant credit decisions with a full audit log of why the client was classified as low or high risk.</li>
                    <li><strong>Credit Advisory:</strong> Enables risk officers to explain credit denials to clients and recommend modifications (e.g. reducing credit amount or term duration).</li>
                    <li><strong>Regulatory Auditing:</strong> Complies with GDPR "Right to Explanation" clauses, facilitating external central bank compliance audits.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    # 8. Future Scope & Upgrades
    with st.expander("Future Scope & Upgrades", expanded=False):
        st.markdown(
            """
            <div style="font-size: 0.85rem; color: #94A3B8; line-height: 1.6;">
                <ul>
                    <li><strong>ADASYN & Borderline-SMOTE:</strong> Integrate other oversampling methods to compare metric gains against standard SMOTE.</li>
                    <li><strong>Tabular Deep Learning:</strong> Implement deep models optimized for tabular data (e.g., TabNet) and evaluate against XGBoost.</li>
                    <li><strong>Real-time API Endpoints:</strong> Deploy model and pipeline via FastAPI microservices for cross-platform integration.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.markdown('</div>', unsafe_allow_html=True)
