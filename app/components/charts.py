import plotly.graph_objects as go


def plot_credit_score_gauge(score: int, grade_info: dict) -> go.Figure:
    """Vẽ đồng hồ Điểm tín dụng (300 - 850) chia 5 vùng màu A -> E."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=int(score),
            number={"font": {"size": 48, "color": grade_info["color"]}},
            title={"text": f"Điểm tín dụng · Hạng {grade_info['grade']} ({grade_info['label']})", "font": {"size": 18}},
            gauge={
                "axis": {"range": [300, 850], "tickwidth": 1},
                "bar": {"color": grade_info["color"], "thickness": 0.28},
                "steps": [
                    {"range": [300, 500], "color": "#fee2e2"},
                    {"range": [500, 580], "color": "#ffedd5"},
                    {"range": [580, 670], "color": "#fef9c3"},
                    {"range": [670, 750], "color": "#dcfce7"},
                    {"range": [750, 850], "color": "#bbf7d0"},
                ],
            },
        )
    )
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=55, b=10))
    return fig


def plot_local_shap_bar(exp_dict: dict, top_n: int = 10) -> go.Figure:
    """Vẽ biểu đồ thanh ngang SHAP cục bộ (Đỏ = Tăng rủi ro, Xanh = Giảm rủi ro)."""
    from src.scoring.explainability import _pretty_feature_name

    pairs = sorted(
        zip(exp_dict["feature_names"], exp_dict["shap_values"]),
        key=lambda x: abs(x[1]),
        reverse=True,
    )[:top_n][::-1]

    labels = [_pretty_feature_name(f) for f, _ in pairs]
    values = [float(v) for _, v in pairs]
    colors = ["#ef4444" if v > 0 else "#22c55e" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in values],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="gray")
    fig.update_layout(
        title="Đóng góp của từng đặc trưng (SHAP cục bộ — Đỏ: Tăng rủi ro | Xanh: Giảm rủi ro)",
        xaxis_title="Giá trị SHAP (log-odds)",
        height=380,
        margin=dict(l=20, r=40, t=45, b=20),
    )
    return fig