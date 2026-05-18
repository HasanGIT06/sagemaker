import streamlit as st
import pandas as pd
import boto3
import json

REGION = "us-east-1"
ENDPOINT_NAME = "churn-endpoint"

def main():
    st.title("ASG 04 MD - Leonardus Hasan - Spaceship Titanic Model Deployment")
    passenger_id    = st.text_input("Passenger ID", "0001_01")
    home_planet     = st.selectbox("Home Planet", ("Earth", "Europa", "Mars"), index=1)
    cryo_sleep      = st.selectbox("Cryo Sleep", (True, False), index=0)
    cabin           = st.text_input("Cabin", "B/0/P")
    destination     = st.selectbox("Destination", ("TRAPPIST-1e", "55 Cancri e", "PSO J318.5-22"), index = 2)
    vip             = st.selectbox("VIP", (True, False), index=0)
    age             = st.number_input("Age", min_value=0, value= 19)
    room_service    = st.slider("Room Service", min_value=0.0, value= 7000.0)
    food_court      = st.slider("Food Court", min_value=0.0, value= 15000.0)
    shopping_mall   = st.slider("Shopping Mall", min_value=0.0, value= 12000.0)
    spa             = st.slider("Spa", min_value=0.0, value= 10000.0)
    vr_deck         = st.slider("VR Deck", min_value=0.0, value= 12000.0)
    name            = st.text_input("Name", "Maham Ofracculy")

    if st.button("Make Prediction"):
        sample_payload = {
            "instances": [
                {
                    "PassengerId": passenger_id,
                    "HomePlanet": home_planet,
                    "CryoSleep": bool(cryo_sleep),
                    "Cabin": cabin,
                    "Destination": destination,
                    "VIP": bool(vip),
                    "Age": int(age),
                    "RoomService": float(room_service),
                    "FoodCourt": float(food_court),
                    "ShoppingMall": float(shopping_mall),
                    "Spa": float(spa),
                    "VRDeck": float(vr_deck),
                    "Name": name
                }
            ]
        }
        
        result = make_prediction(sample_payload)
        if result is not None:
            pred_class = result["predictions"][0]
            if pred_class == 1:
                st.success("✅ Passenger will be transported")
            else:
                st.error("❌ Passenger will NOT be transported")
            st.json(result)

def make_prediction(payload):
    try:
        runtime = boto3.client("sagemaker-runtime", region_name=REGION)
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT_NAME,
            ContentType="application/json",
            Accept="application/json",
            Body=json.dumps(payload)
        )

        return json.loads(response["Body"].read().decode("utf-8"))
        
    except Exception as e:
        st.error(f"Error Connection to SageMaker Endpoint: {e}")
        return None

if __name__ == "__main__":
    main()