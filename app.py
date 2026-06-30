import json
import os
from typing import Optional

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except Exception:
    genai = None
    types = None

MODEL_NAME = "gemini-2.5-flash"


def get_streamlit_secret(name: str) -> Optional[str]:
    try:
        return st.secrets.get(name)
    except Exception:
        return None


@st.cache_data
def load_config() -> dict:
    try:
        with open("config.json", "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {
            "bot_name": "GymBot",
            "out_of_scope_message": "Yêu cầu này nằm ngoài phạm vi tư vấn bài tập và dinh dưỡng thể hình của tôi."
        }


@st.cache_data
def load_exercises() -> pd.DataFrame:
    try:
        return pd.read_csv("bai_tap.csv", encoding="utf-8")
    except Exception:
        # Dữ liệu fallback
        return pd.DataFrame({
            "Nhóm cơ": ["Cơ ngực (Chest)", "Cơ lưng (Back)"],
            "Bài tập": ["Barbell Bench Press", "Deadlift"],
            "Năng suất tập": ["4 sets x 8 reps", "4 sets x 5 reps"],
            "Thời gian tập": ["12 phút", "15 phút"]
        })


@st.cache_data
def load_nutrition() -> pd.DataFrame:
    # Hàm mới để nạp dữ liệu thực phẩm
    try:
        return pd.read_csv("thuc_pham.csv", encoding="utf-8")
    except Exception:
        return pd.DataFrame({
            "Mục tiêu": ["Tăng cơ", "Giảm mỡ"],
            "Tên thực phẩm": ["Ức gà", "Khoai lang"],
            "Thành phần chính": ["Protein cao", "Tinh bột hấp thu chậm"],
            "Vai trò với người tập": ["Xây dựng cơ", "Cung cấp năng lượng"]
        })


def load_api_key() -> Optional[str]:
    load_dotenv()
    return (
        os.getenv("GEMINI_API_KEY")
        or get_streamlit_secret("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or get_streamlit_secret("GOOGLE_API_KEY")
    )


@st.cache_resource
def create_client(api_key: Optional[str]):
    if not api_key or genai is None:
        return None
    return genai.Client(api_key=api_key)


def build_context_text(df_ex: pd.DataFrame, df_nu: pd.DataFrame) -> str:
    # Gộp cả 2 nguồn dữ liệu thành ngữ cảnh cho AI
    ex_lines = []
    for _, row in df_ex.iterrows():
        ex_lines.append(f"- Nhóm cơ: {row['Nhóm cơ']} | Bài tập: {row['Bài tập']} | Năng suất: {row['Năng suất tập']} | Thời gian: {row['Thời gian tập']}")
        
    nu_lines = []
    for _, row in df_nu.iterrows():
        nu_lines.append(f"- Mục tiêu: {row['Mục tiêu']} | Thực phẩm: {row['Tên thực phẩm']} | Thành phần: {row['Thành phần chính']} | Vai trò: {row['Vai trò với người tập']}")
        
    return "--- DỮ LIỆU BÀI TẬP ---\n" + "\n".join(ex_lines) + "\n\n--- DỮ LIỆU DINH DƯỠNG ---\n" + "\n".join(nu_lines)


def build_system_instruction(config: dict) -> str:
    bot_name = config.get("bot_name", "GymBot")
    out_of_scope_message = config.get("out_of_scope_message", "Yêu cầu nằm ngoài phạm vi.")
    return "\n".join([
        f"Bạn tên là {bot_name}, một huấn luyện viên ảo chuyên nghiệp phụ trách cả mảng thiết kế bài tập và tư vấn thực phẩm dinh dưỡng.",
        "Nhiệm vụ của bạn là hỗ trợ người dùng tra cứu bài tập theo nhóm cơ HOẶC đề xuất thực phẩm phù hợp dựa theo mục tiêu tập luyện (tăng cơ, giảm mỡ, ăn trước tập) từ dữ liệu được cung cấp.",
        "",
        "Nguyên tắc trả lời:",
        "1. Luôn trả lời ngắn gọn, có cấu trúc rõ ràng (sử dụng bullet point), lịch sự và truyền động lực.",
        "2. Khi khách hàng hỏi về ăn uống/thực phẩm, hãy dựa vào bảng 'DỮ LIỆU DINH DƯỠNG' để tư vấn chính xác tên thực phẩm, thành phần và vai trò.",
        "3. Khuyến khích kết hợp khéo léo giữa bài tập và thực phẩm (Ví dụ nếu họ muốn tăng cơ ngực, hãy gợi ý bài tập ngực + nhắc nhở ăn thực phẩm giàu protein như ức gà, thịt bò trong dữ liệu).",
        f"4. Nếu câu hỏi lạc đề sang chủ đề khác không có trong dữ liệu, trả lời đúng câu sau: \"{out_of_scope_message}\"",
        "5. Không tự bịa ra các loại thực phẩm chức năng thần thánh hóa nếu dữ liệu không có.",
    ])


def mock_response(prompt: str, df_ex: pd.DataFrame, df_nu: pd.DataFrame, config: dict) -> str:
    prompt_lower = prompt.lower()
    
    # Xử lý Mock phản hồi về ăn uống
    if any(k in prompt_lower for k in ["ăn", "thực phẩm", "dinh dưỡng", "uống", "food", "protein", "calo"]):
        response = "💪 **Đề xuất dinh dưỡng phù hợp từ GymBot:**\n\n"
        if any(k in prompt_lower for k in ["giảm mỡ", "gầy", "béo", "fat"]):
            filtered = df_nu[df_nu["Mục tiêu"].str.contains("Giảm mỡ", case=False)]
            response += "Dành cho mục tiêu **Giảm mỡ**:\n"
        elif any(k in prompt_lower for k in ["trước tập", "pre", "năng lượng"]):
            filtered = df_nu[df_nu["Mục tiêu"].str.contains("trước tập", case=False)]
            response += "Dành cho mục tiêu **Nạp năng lượng trước tập**:\n"
        else:
            filtered = df_nu[df_nu["Mục tiêu"].str.contains("Tăng cơ", case=False)]
            response += "Dành cho mục tiêu **Phát triển cơ bắp (Tăng cơ)**:\n"
            
        for _, row in filtered.iterrows():
            response += f"- **{row['Tên thực phẩm']}**: {row['Thành phần chính']} -> *{row['Vai trò với người tập']}*\n"
        return response

    # Xử lý phần tra cứu bài tập (như cũ)
    for muscle in df_ex["Nhóm cơ"].unique():
        muscle_clean = muscle.split("(")[0].strip().lower()
        if muscle_clean in prompt_lower:
            filtered_df = df_ex[df_ex["Nhóm cơ"] == muscle]
            res = f"Danh sách bài tập cho **{muscle}**:\n"
            for _, row in filtered_df.iterrows():
                res += f"- **{row['Bài tập']}** ({row['Năng suất tập']} | {row['Thời gian tập']})\n"
            return res

    return config.get("out_of_scope_message")


def ask_bot(prompt: str, messages: list[dict], client, df_ex: pd.DataFrame, df_nu: pd.DataFrame, config: dict, use_mock: bool) -> str:
    if use_mock or client is None:
        return mock_response(prompt, df_ex, df_nu, config)

    system_instruction = build_system_instruction(config)
    context = build_context_text(df_ex, df_nu)
    history_text = []
    for msg in messages[-6:]:
        role = "Hội viên" if msg["role"] == "user" else "GymBot"
        history_text.append(f"{role}: {msg['content']}")
        
    user_content = (
        "HỆ THỐNG CƠ SỞ DỮ LIỆU CỦA GYMBOT:\n" + context +
        "\n\nLịch sử cuộc trò chuyện:\n" + "\n".join(history_text) +
        "\n\nYêu cầu mới từ hội viên:\n" + prompt
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.3,
            ),
        )
        return response.text or "Tôi chưa tìm được câu trả lời phù hợp."
    except Exception as exc:
        return f"Lỗi kết nối API, tự động chuyển sang Mock dữ liệu nội bộ. Chi tiết: {exc}"


def gym_chatbot():
    config = load_config()
    df_exercises = load_exercises()
    df_nutrition = load_nutrition() # Load file dinh dưỡng
    api_key = load_api_key()
    client = create_client(api_key)
    
    st.set_page_config(page_title="GymBot Pro", page_icon="💪")
    
    # Thêm CSS tone đen cam thể thao
    st.markdown("""
    <style>
    .stApp { background: linear-gradient(135deg, #111, #d35400); color: white; }
    .stMarkdown, p, h1, h2, h3, span { color: white !important; }
    .stSidebar { background-color: rgba(20, 20, 20, 0.95) !important; }
    </style>
    """, unsafe_allow_html=True)
    
    st.title("💪 GymBot Pro - Bài Tập & Dinh Dưỡng")
    st.write("Huấn luyện viên ảo hỗ trợ tra cứu bài tập hình thể và đề xuất thực phẩm tối ưu cho Gymer.")

    with st.sidebar:
        st.header("🏋️‍♂️ Bảng Điều Khiển")
        use_mock = st.toggle("Sử dụng Mock Response", value=not bool(api_key))
        st.markdown("---")
        st.markdown("**💡 Gợi ý câu hỏi dinh dưỡng:**")
        st.markdown("- *Nên ăn gì trước khi đi tập để có năng lượng?*")
        st.markdown("- *Tập cơ ngực xong thì nên ăn thực phẩm gì để tăng cơ tốt?*")
        st.markdown("- *Mình đang muốn giảm mỡ, khuyên mình thực đơn ăn với?*")
        st.markdown("---")
        
        # Cho phép chọn xem tab bài tập hoặc thực phẩm ở thanh bên
        data_tab = st.radio("Xem kho dữ liệu gốc:", ["100 Bài tập", "Thực phẩm bổ trợ"])
        if data_tab == "100 Bài tập":
            st.dataframe(df_exercises, height=200)
        else:
            st.dataframe(df_nutrition, height=200)

    if "conversation_log" not in st.session_state:
        st.session_state.conversation_log = [
            {"role": "assistant", "content": "Xin chào! Tôi đã được cập nhật kiến thức về Dinh dưỡng thể hình. Bạn muốn tư vấn bài tập nhóm cơ hay thực phẩm ăn uống hôm nay?"}
        ]

    for message in st.session_state.conversation_log:
        with st.chat_message(message["role"]):
            st.write(message["content"])

    prompt = st.chat_input("Hỏi GymBot về bài tập hoặc thực phẩm...")
    if prompt:
        st.session_state.conversation_log.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)

        bot_reply = ask_bot(
            prompt=prompt,
            messages=st.session_state.conversation_log,
            client=client,
            df_ex=df_exercises,
            df_nu=df_nutrition,
            config=config,
            use_mock=use_mock,
        )

        st.session_state.conversation_log.append({"role": "assistant", "content": bot_reply})
        with st.chat_message("assistant"):
            st.write(bot_reply)


if __name__ == "__main__":
    gym_chatbot()