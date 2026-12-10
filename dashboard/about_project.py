"""About Project page summarizing academic scope, dataset, approved methods, and architecture."""

from __future__ import annotations

from typing import Any

import streamlit as st

from dashboard.styles import PALETTE, render_html, render_section_heading


def render_about_project_page(eval_artifacts: dict[str, Any]) -> None:
    render_section_heading(
        "About Project",
        "Explainable Remaining Useful Life Estimation and Failure Prediction of Turbofan Engines using Ensemble Learning on Multivariate Sensor Data",
    )

    col1, col2 = st.columns(2)
    with col1:
        render_html(
            f"""
            <div class="aero-card">
                <div style="font-weight:700;color:{PALETTE['dark_navy']};margin-bottom:0.5rem;">
                    Project Identity & Objectives
                </div>
                <div style="font-size:0.9rem;line-height:1.65;color:{PALETTE['text_primary']};">
                    <b>Short Title:</b> Explainable Ensemble Learning for Remaining Useful Life Prediction of Turbofan Engines using NASA C-MAPSS<br/>
                    <b>Primary Dataset:</b> NASA C-MAPSS <code>FD002</code> (260 train engines, 259 test engines, 6 operating conditions)<br/><br/>
                    <b>Core Objectives:</b>
                    <ol style="margin-top:0.25rem;padding-left:1.2rem;">
                        <li>Estimate Remaining Useful Life (RUL) via regression (capped at 125 cycles).</li>
                        <li>Predict failure within 30 operating cycles via binary classification.</li>
                        <li>Compare conventional ML baselines against Ensemble Learning models.</li>
                        <li>Evaluate Ensemble Learning performance via engine-wise 5-fold GroupKFold CV & official test set.</li>
                        <li>Explain global and local predictions using SHAP.</li>
                        <li>Deploy a causal predictive maintenance intelligence dashboard.</li>
                    </ol>
                </div>
            </div>
            """
        )

    with col2:
        render_html(
            f"""
            <div class="aero-card">
                <div style="font-weight:700;color:{PALETTE['dark_navy']};margin-bottom:0.5rem;">
                    Approved Methodology & Academic Compliance
                </div>
                <div style="font-size:0.9rem;line-height:1.65;color:{PALETTE['text_primary']};">
                    <b>Approved Algorithms Used:</b>
                    <ul style="margin-top:0.25rem;padding-left:1.2rem;">
                        <li><b>Baselines & Kernel Models:</b> Ridge Regression, Logistic Regression, SVR, SVC, Decision Trees.</li>
                        <li><b>Ensemble Learning:</b> Random Forest, Extra Trees, XGBoost, LightGBM, and Group-OOF Stacking Ensembles.</li>
                        <li><b>Feature Selection:</b> Correlation Filtering, Mutual Information, RFE, and PCA ablation.</li>
                        <li><b>Explainability:</b> SHAP (TreeExplainer & end-to-end PermutationExplainer).</li>
                    </ul>
                    <b>Academic Note:</b> This project strictly uses <b>Ensemble Learning</b> (not Expectation-Maximization)
                    and avoids prohibited methods (ANN/MLP, Naive Bayes, K-Means, k-NN, GMM, KNNImputer, SMOTE).
                </div>
            </div>
            """
        )

    val_info = eval_artifacts.get("dataset_validation", {}).get("download", {})
    render_html(
        f"""
        <div class="aero-card">
            <div style="font-weight:700;color:{PALETTE['dark_navy']};margin-bottom:0.4rem;">
                Dataset Provenance & Citations
            </div>
            <div style="font-size:0.88rem;line-height:1.6;color:{PALETTE['text_secondary']};">
                Original Source: <a href="https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/#turbofan" target="_blank">NASA Ames Prognostics Data Repository</a>
                &nbsp;|&nbsp; Acquisition Method: <code>{val_info.get('source_type', 'verified_public_mirror_fallback')}</code><br/>
                Citation: A. Saxena, K. Goebel, D. Simon, and N. Eklund, <i>"Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,"</i> PHM08, 2008.
            </div>
        </div>
        """
    )
