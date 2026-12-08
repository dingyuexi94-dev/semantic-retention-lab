"""Plotly position profiles, grouped bars and content heatmaps."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .grouping import group_stats
from .vectorize import LEXICAL

PALETTE = ["#655076", "#A070A0", "#506781", "#846036", "#447268", "#9A4C64", "#426994", "#585364"]


def style(fig):
    fig.update_layout(template="plotly_white", paper_bgcolor="#F7F5F1", plot_bgcolor="#F7F5F1",
                      font_color="#282332", margin=dict(l=16, r=16, t=28, b=16),
                      legend_title_text="Summary version")
    return fig


def lower_bound(analysis):
    return 0 if analysis.method == LEXICAL else -1


def position_chart(analysis):
    fig = go.Figure()
    for index, result in enumerate(analysis.summaries):
        fig.add_scatter(x=[segment.position for segment in analysis.segments], y=result.segment_scores,
                        customdata=[segment.number for segment in analysis.segments],
                        mode="lines+markers", name=result.name, line_color=PALETTE[index % len(PALETTE)],
                        hovertemplate="Segment %{customdata}<br>Position %{x:.1%}<br>Cosine %{y:.3f}<extra>%{fullData.name}</extra>")
    fig.update_xaxes(title="Relative source position", tickformat=".0%", range=[0, 1])
    fig.update_yaxes(title=analysis.method, range=[lower_bound(analysis), 1.03])
    return style(fig)


def bins_chart(analysis):
    data = pd.DataFrame(group_stats(analysis, "position"))
    fig = px.bar(data, x="Group", y="Mean cosine", color="Version", barmode="group",
                 hover_data=["Segments"], color_discrete_sequence=PALETTE)
    fig.update_xaxes(title="Source position bin", type="category")
    fig.update_yaxes(range=[lower_bound(analysis), 1.03])
    return style(fig)


def content_heatmap(analysis):
    data = pd.DataFrame(group_stats(analysis, "content"))
    groups = data["Group"].unique().tolist()
    names = [summary.name for summary in analysis.summaries]
    means = data.pivot(index="Group", columns="Version", values="Mean cosine").reindex(index=groups, columns=names)
    counts = data.pivot(index="Group", columns="Version", values="Segments").reindex(index=groups, columns=names)
    fig = go.Figure(go.Heatmap(
        z=means.to_numpy(), x=names, y=groups, customdata=counts.to_numpy(), hoverongaps=False,
        zmin=lower_bound(analysis), zmax=1,
        colorscale=["#E7DFEF", "#B7A2CA", "#655076", "#282332"],
        colorbar=dict(title="Cosine"),
        hovertemplate="%{x}<br>%{y}<br>Mean %{z:.3f}<br>%{customdata} segments<extra></extra>",
    ))
    for row, group in enumerate(groups):
        for col, name in enumerate(names):
            value = means.iloc[row, col]
            fig.add_annotation(x=name, y=group, text="—" if pd.isna(value) else f"{value:.2f}", showarrow=False,
                               font_color="#F7F5F1" if pd.notna(value) and value > 0.65 else "#282332")
    fig.update_yaxes(autorange="reversed")
    return style(fig)
