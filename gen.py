import pandas as pd
import numpy as np

np.random.seed(42)

n_units = 1000
max_life = 300

def generate_dataset_v3():

    records = []

    for unit_id in range(n_units):

        life = np.random.randint(220, max_life)
        failure_type = np.random.choice([1, 2, 3, 4])  # тип отказа

        for t in range(life):

            rul = life - t
            wear = 1 - rul / life
            degradation = 1 + wear ** 2

            vib_x = np.random.normal(1.0 * degradation, 0.05)
            vib_y = np.random.normal(1.0 * degradation, 0.05)
            vib_z = np.random.normal(1.0 * degradation, 0.05)
            kurt = np.random.normal(3.0 * degradation, 0.3)
            temp = np.random.normal(45 + 10 * wear, 1.5)
            rpm = np.random.normal(1500, 30)

            failure = 0
            failure_class = 0

            if rul < 20:

                failure = 1
                failure_class = failure_type

                if failure_type == 1:  # дисбаланс
                    vib_x *= 1.5
                    rpm += 80

                elif failure_type == 2:  # подшипник
                    vib_z *= 1.6
                    kurt *= 1.8

                elif failure_type == 3:  # перегрев
                    temp += 15

                elif failure_type == 4:
                    vib_x *= 1.5
                    vib_y *= 1.6
                    vib_z *= 1.8

            record = {
                "unit_id": unit_id,
                "time": t,
                "vib_rms_x": vib_x,
                "vib_rms_y": vib_y,
                "vib_rms_z": vib_z,
                "kurtosis": kurt,
                "temperature": temp,
                "rpm": rpm,
                "RUL": rul,
                "failure": failure,
                "failure_type": failure_class
            }

            records.append(record)

    df = pd.DataFrame(records)
    df.to_csv("synthetic_dataset_v3.csv", index=False)

    print("Датасет V3 создан.")

generate_dataset_v3()
