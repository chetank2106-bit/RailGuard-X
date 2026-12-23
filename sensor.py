
import random


def get_sensor_data():

    temperature = round(random.uniform(25, 40), 1)
    gas_level = random.randint(0, 100)
    smoke_level = random.randint(0, 100)
    vibration = random.randint(0, 100)

    return {
        "temperature": temperature,
        "gas": gas_level,
        "smoke": smoke_level,
        "vibration": vibration
    }


# Demo sensor data
def get_demo_sensor_data(mode="NORMAL"):

    if mode == "NORMAL":
        return {
            "temperature": 28.0,
            "gas": 15,
            "smoke": 10,
            "vibration": 12
        }

    elif mode == "WARNING":
        return {
            "temperature": 33.5,
            "gas": 50,
            "smoke": 45,
            "vibration": 50
        }

    elif mode == "HIGH":
        return {
            "temperature": 38.0,
            "gas": 90,
            "smoke": 85,
            "vibration": 90
        }

    return get_sensor_data()


# Check sensor status
def check_sensor_status(data):

    status = {}

    # Temperature
    if data["temperature"] > 35:
        status["temperature"] = "ABNORMAL"
    elif data["temperature"] > 32:
        status["temperature"] = "WARNING"
    else:
        status["temperature"] = "NORMAL"

    # Gas
    if data["gas"] > 70:
        status["gas"] = "ABNORMAL"
    elif data["gas"] > 40:
        status["gas"] = "WARNING"
    else:
        status["gas"] = "NORMAL"

    # Smoke
    if data["smoke"] > 70:
        status["smoke"] = "ABNORMAL"
    elif data["smoke"] > 40:
        status["smoke"] = "WARNING"
    else:
        status["smoke"] = "NORMAL"

    # Vibration
    if data["vibration"] > 70:
        status["vibration"] = "ABNORMAL"
    elif data["vibration"] > 40:
        status["vibration"] = "WARNING"
    else:
        status["vibration"] = "NORMAL"

    return status


# Calculate sensor risk
def calculate_sensor_risk(status):

    risk_score = 0

    if status["temperature"] == "ABNORMAL":
        risk_score += 20
    elif status["temperature"] == "WARNING":
        risk_score += 10

    if status["gas"] == "ABNORMAL":
        risk_score += 30
    elif status["gas"] == "WARNING":
        risk_score += 15

    if status["smoke"] == "ABNORMAL":
        risk_score += 30
    elif status["smoke"] == "WARNING":
        risk_score += 15

    if status["vibration"] == "ABNORMAL":
        risk_score += 20
    elif status["vibration"] == "WARNING":
        risk_score += 10

    return min(risk_score, 100)


# Sensor risk level
def get_sensor_risk_level(score):

    if score <= 30:
        return "LOW"

    elif score <= 60:
        return "MEDIUM"

    else:
        return "HIGH"


# Main testing
if __name__ == "__main__":

    data = get_sensor_data()

    status = check_sensor_status(data)

    sensor_risk = calculate_sensor_risk(status)

    sensor_risk_level = get_sensor_risk_level(sensor_risk)

    print("RailGuard-X Virtual Sensors")
    print("----------------------------")

    print(
        "Temperature:",
        data["temperature"],
        "°C ->",
        status["temperature"]
    )

    print(
        "Gas Level:",
        data["gas"],
        "->",
        status["gas"]
    )

    print(
        "Smoke Level:",
        data["smoke"],
        "->",
        status["smoke"]
    )

    print(
        "Vibration:",
        data["vibration"],
        "->",
        status["vibration"]
    )

    print("----------------------------")
    print("Sensor Risk Score:", sensor_risk, "/100")
    print("Sensor Risk Level:", sensor_risk_level)
