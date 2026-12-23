import time
import threading

try:
    import winsound
    WINDOWS_SOUND = True
except ImportError:
    WINDOWS_SOUND = False


class AlertManager:

    def __init__(self):

        # Last alert time
        self.last_alert_time = 0

        # Minimum gap between alerts
        self.cooldown = 5

        # Prevent multiple alerts at same time
        self.alert_lock = threading.Lock()


    def trigger_alert(self, risk_level):

        # Alert only for HIGH risk
        if risk_level != "HIGH":
            return

        current_time = time.time()

        # Cooldown check
        if current_time - self.last_alert_time < self.cooldown:
            return

        with self.alert_lock:

            # Double check after lock
            current_time = time.time()

            if current_time - self.last_alert_time < self.cooldown:
                return

            self.last_alert_time = current_time

            # Start sound separately
            threading.Thread(
                target=self._play_sound,
                daemon=True
            ).start()


    def _play_sound(self):

        try:

            if WINDOWS_SOUND:

                # 3 short beeps
                for _ in range(3):

                    winsound.Beep(
                        1000,
                        300
                    )

                    time.sleep(0.15)

            else:

                print("\a")


        except Exception as e:

            print(
                f"Alert sound error: {e}"
            )