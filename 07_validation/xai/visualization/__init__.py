"""XAI visualization renderers.

此 package 集中管理所有 matplotlib / seaborn / heatmap / SHAP / attention
繪圖邏輯。XAI pipeline 只負責產生表格與 tensor，不直接寫 plotting code，
方便之後手動調整 style 或替換輸出格式。
"""

from .style import FIG_DPI, save_figure, set_publication_style

__all__ = ["FIG_DPI", "save_figure", "set_publication_style"]
