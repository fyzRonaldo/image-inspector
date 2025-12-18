import streamlit as st
import pandas as pd
import requests
from PIL import Image, UnidentifiedImageError
import io
import math
from typing import Tuple, Optional

# ==================== 配置和样式 ====================
st.set_page_config(
    page_title="图片检测可视化工具",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        font-weight: bold;
    }
    .error-box {
        border: 2px solid #ff4b4b;
        border-radius: 5px;
        padding: 10px;
        background-color: #ffe6e6;
        margin: 10px 0;
    }
    .info-box {
        border: 2px solid #4CAF50;
        border-radius: 5px;
        padding: 10px;
        background-color: #e6ffe6;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# ==================== 核心函数 ====================
def parse_detection(det: str) -> Tuple[int, int, int, int, int, int]:
    """解析检测框: 'xmin:ymin:xmax:ymax:height:width' """
    parts = str(det).strip().split(":")
    if len(parts) != 6:
        raise ValueError(f"检测框格式错误: {det}")
    return tuple(int(float(x)) for x in parts)

def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(v, hi))

@st.cache_data(show_spinner=False)
def load_and_validate_csv(uploaded_file) -> Optional[pd.DataFrame]:
    """加载并验证CSV文件"""
    try:
        df = pd.read_csv(uploaded_file)
        
        # 兼容列名
        if "image_url" not in df.columns and "图片链接" in df.columns:
            df = df.rename(columns={"图片链接": "image_url"})

        need = {"nid", "detection", "image_url"}
        missing = need - set(df.columns)
        if missing:
            st.error(f"CSV缺少必要列: **{', '.join(missing)}**")
            return None

        # 清理数据
        df["nid"] = df["nid"].astype(str)
        df["detection"] = df["detection"].astype(str)
        df["image_url"] = df["image_url"].astype(str)
        df = df.drop_duplicates(subset=["nid", "detection", "image_url"]).reset_index(drop=True)
        
        return df
    except Exception as e:
        st.error(f"CSV文件读取失败: **{str(e)}**")
        return None

@st.cache_data(show_spinner=False, ttl=3600)  # 缓存1小时
def fetch_image(url: str) -> Optional[Image.Image]:
    """下载图片（带缓存）"""
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
        img = Image.open(io.BytesIO(response.content)).convert("RGB")
        return img
    except Exception as e:
        st.warning(f"图片下载失败: {url[:50]}... 错误: {str(e)}")
        return None

def crop_by_detection(img: Image.Image, det: str) -> Optional[Image.Image]:
    """根据检测框裁剪图片"""
    try:
        xmin, ymin, xmax, ymax, h, w = parse_detection(det)
        W, H = img.size

        # 比例映射
        sx = W / w if w else 1.0
        sy = H / h if h else 1.0

        x1 = int(round(xmin * sx))
        y1 = int(round(ymin * sy))
        x2 = int(round(xmax * sx))
        y2 = int(round(ymax * sy))

        # 边界检查
        x1 = clamp(x1, 0, W)
        x2 = clamp(x2, 0, W)
        y1 = clamp(y1, 0, H)
        y2 = clamp(y2, 0, H)

        if x2 <= x1 or y2 <= y1:
            return None
        return img.crop((x1, y1, x2, y2))
    except Exception as e:
        st.warning(f"裁剪失败: {det} - {str(e)}")
        return None

def process_image(url: str, det: str, show_original: bool) -> Tuple[Optional[Image.Image], Optional[Image.Image]]:
    """处理单张图片：下载并裁剪"""
    img = fetch_image(url)
    if img is None:
        return None, None
    
    cropped = crop_by_detection(img, det)
    if show_original:
        return img, cropped
    return None, cropped

# ==================== 主界面 ====================
def main():
    st.title("🖼️ 图片检测可视化工具")
    st.markdown("上传CSV文件，自动根据检测框裁剪并展示图片")
    
    # 文件上传
    uploaded_file = st.file_uploader(
        "上传CSV文件（支持拖拽）",
        type=["csv"],
        help="文件必须包含三列：nid, detection, image_url"
    )
    
    if uploaded_file is None:
        st.info("📂 请上传CSV文件开始分析")
        
        # 显示示例格式
        with st.expander("📋 查看CSV格式示例"):
            st.markdown("""
            **必需列名**：
            - `nid`: 图片ID
            - `detection`: 检测框坐标（格式: xmin:ymin:xmax:ymax:height:width）
            - `image_url`: 图片链接
            
            **示例数据**：
            ```csv
            nid,detection,image_url
            001,10:20:100:150:500:400,https://example.com/image1.jpg
            002,5:5:80:90:600:800,https://example.com/image2.jpg
            003,15:30:120:180:400:600,https://example.com/image3.jpg
            ```
            """)
        return
    
    # 加载数据
    df = load_and_validate_csv(uploaded_file)
    if df is None:
        return
    
    # 统计信息
    st.sidebar.success(f"✅ 加载成功！共 **{len(df)}** 条记录")
    
    # 控制面板
    st.sidebar.header("⚙️ 控制面板")
    
    # nid选择
    nids = sorted(df["nid"].unique())
    selected_nid = st.sidebar.selectbox(
        "选择 nid",
        options=nids,
        format_func=lambda x: f"{x} ({len(df[df['nid'] == x])} 张图片)"
    )
    
    # 布局设置
    per_row = st.sidebar.slider("每行显示张数", 1, 6, 3)
    show_original = st.sidebar.checkbox("同时显示原图", value=False)
    
    # 刷新按钮
    if st.sidebar.button("🔄 刷新显示", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    
    # 筛选数据
    sub_df = df[df["nid"] == selected_nid].reset_index(drop=True)
    
    if len(sub_df) == 0:
        st.warning(f"nid `{selected_nid}` 没有数据")
        return
    
    # 显示数据表
    with st.expander(f"📊 查看原始数据 ({len(sub_df)} 条)", expanded=False):
        st.dataframe(sub_df[["nid", "detection", "image_url"]], use_container_width=True)
    
    # 处理并展示图片
    st.subheader(f"🎯 nid: {selected_nid} 的图片展示")
    
    # 创建列布局
    cols = st.columns(per_row)
    
    # 进度条
    progress_bar = st.progress(0)
    
    # 存储所有图片
    image_cells = []
    errors = []
    
    # 处理每张图片
    for idx, rec in sub_df.iterrows():
        url = rec["image_url"]
        det = rec["detection"]
        
        # 更新进度
        progress = (idx + 1) / len(sub_df)
        progress_bar.progress(progress, text=f"处理中... {idx+1}/{len(sub_df)}")
        
        # 创建标题
        title = f"**#{idx+1}** | det: `{det}`\n\n[原链接]({url})"
        
        try:
            # 处理图片
            original_img, cropped_img = process_image(url, det, show_original)
            
            if cropped_img is None:
                errors.append(f"#{idx+1}: 无效的检测框或裁剪失败")
                continue
            
            # 显示图片
            col_idx = idx % per_row
            with cols[col_idx]:
                st.markdown(title)
                
                if show_original and original_img:
                    st.image(original_img, caption="原图", use_container_width=True)
                
                st.image(cropped_img, caption="裁剪后", use_container_width=True)
                
        except Exception as e:
            errors.append(f"#{idx+1}: {str(e)}")
            with cols[idx % per_row]:
                st.error(f"处理失败\n\n{str(e)[:50]}...")
    
    # 完成
    progress_bar.empty()
    
    # 显示错误汇总
    if errors:
        with st.expander(f"⚠️ 加载失败 ({len(errors)} 张)", expanded=False):
            for err in errors:
                st.error(err)

# ==================== 运行 ====================
if __name__ == "__main__":
    main()