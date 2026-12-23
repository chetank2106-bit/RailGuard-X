def calculate_final_risk(camera_risk, sensor_risk):

    # Basic weighted fusion
    final_score = (camera_risk * 0.60) + (sensor_risk * 0.40)

    # Smart risk boost
    if camera_risk >= 60 and sensor_risk >= 60:
        final_score += 15

    elif camera_risk >= 60 and sensor_risk >= 31:
        final_score += 8

    elif camera_risk >= 31 and sensor_risk >= 60:
        final_score += 8

    # Keep score within 0-100
    final_score = min(round(final_score), 100)

    return final_score


def get_final_risk_level(score):

    if score <= 30:
        return "LOW"

    elif score <= 60:
        return "MEDIUM"

    else:
        return "HIGH"


if __name__ == "__main__":

    camera_risk = 70
    sensor_risk = 65

    final_score = calculate_final_risk(
        camera_risk,
        sensor_risk
    )

    final_level = get_final_risk_level(final_score)

    print("RailGuard-X Smart Risk Fusion")
    print("------------------------------")

    print("Camera Risk :", camera_risk, "/100")
    print("Sensor Risk :", sensor_risk, "/100")

    print("------------------------------")

    print("FINAL RISK  :", final_score, "/100")
    print("RISK LEVEL  :", final_level)