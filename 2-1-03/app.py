import gradio as gr
import numpy as np
import keras
import joblib

loaded_model = keras.models.load_model("solar_ann.keras")
loaded_scaler = joblib.load("solar_scaler.pkl")

def predict_solar_ann(temp, precipitation, humidity, cloud, radiation, capacity):
    raw_input = np.array([[temp, precipitation, humidity, cloud, radiation]], dtype="float32")
    scaled_input = loaded_scaler.transform(raw_input)
    efficiency = float(loaded_model.predict(scaled_input, verbose=0)[0][0])
    efficiency = max(0.0, efficiency)
    expected_kwh = efficiency * capacity
    return (
        f"☀️ 예상 발전 효율 (일평균 발전시간): {efficiency:.2f} kWh/kW\n"
        f"⚡ 내 설비({capacity} kW) 하루 예상 발전량: {expected_kwh:.2f} kWh"
    )

demo = gr.Interface(
    fn=predict_solar_ann,
    inputs=[
        gr.Number(label="기온 (°C)", value=20.0),
        gr.Number(label="강수량 (mm)", value=0.0),
        gr.Number(label="습도 (%)", value=50.0),
        gr.Number(label="운량 (0~10)", value=2.0),
        gr.Number(label="일사량", value=1.5),
        gr.Number(label="내 태양광 설비 용량 (kW)", value=3.0)
    ],
    outputs=gr.Textbox(label="인공신경망 예측 결과", lines=3),
    title="☀️ 맞춤형 태양광 발전량 예측기",
    description="기상 조건과 본인의 설비 용량을 입력하면 딥러닝 모델이 계산합니다."
)

if __name__ == "__main__":
    demo.launch(share=True)
