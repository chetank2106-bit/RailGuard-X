🚆 RailGuard-X

AI-Based Railway Safety Monitoring System

RailGuard-X is an AI and IoT-based railway safety monitoring prototype designed to identify unattended baggage and support early risk assessment through camera-based detection and environmental sensor inputs.

🎯 Project Objective

To develop a smart monitoring system that can detect unattended baggage, assess potential risk indicators, and maintain security event records.

✨ Key Features

- AI-based baggage detection using YOLO.
- Object tracking and unattended baggage monitoring.
- Camera-based risk assessment.
- Environmental sensor monitoring.
- Combined risk assessment.
- Security event history.
- Streamlit-based monitoring dashboard.
- Local alert functionality.

🛠️ Technologies Used

- Python
- OpenCV
- YOLO
- ByteTrack
- Streamlit
- SQLite
- IoT (planned hardware integration)

🏗️ System Architecture

Camera Input → Object Detection → Object Tracking → Unattended Object Analysis

Environmental Sensor Input → Sensor Risk Assessment

Camera Risk + Sensor Risk → Risk Fusion Engine → Dashboard & Event History

📸 Project Screenshots

Live Risk Monitoring

"Risk Monitoring" (screenshots/risk-monitoring.png)

Security Event History

"Event History" (screenshots/event-history.png)

Unattended Bag Detection

"Bag Detection" (screenshots/bag-detection.png)

Bag Risk Monitor

"Bag Monitor" (screenshots/bag-monitor.png)

⚙️ Installation and Setup

1. Clone the repository:
   
   "git clone https://github.com/chetank2106-bit/RailGuard-X.git"

2. Open the project folder:
   
   "cd RailGuard-X"

3. Create a virtual environment:
   
   "python -m venv .venv"

4. Activate it on Windows:
   
   ".venv\Scripts\activate"

5. Install dependencies:
   
   "pip install -r requirements.txt"

6. Run the application:
   
   "streamlit run dashboard.py"

🚧 Current Development Status

This project is currently a prototype under development.

- Camera input currently uses a laptop webcam.
- Environmental sensor readings are simulated.
- Physical ESP32-CAM and sensor integration is planned.
- Remote RPF notification and production deployment are future development goals.

🔮 Future Enhancements

- ESP32-CAM integration.
- Physical environmental sensor integration.
- MQTT-based device communication.
- Secure remote alert notifications.
- Improved database and evidence management.
- Authentication and deployment security.
- Real-world testing and validation.

👨‍💻 Developer

Chetan Kumar

B.Tech – Computer Science and Engineering

---

RailGuard-X is an early screening and risk-prioritization prototype. It does not confirm the presence of explosives, narcotics, or other prohibited substances.
