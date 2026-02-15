import os
import json
import hashlib
import datetime
import uuid

class ModelRegistry:

    def __init__(self):
        self.registry = {}

    def register_model(self, name, path, version):
        model_hash = self._calculate_hash(path)

        self.registry[name] = {
            "path": path,
            "version": version,
            "hash": model_hash
        }

    def _calculate_hash(self, filepath):
        sha256 = hashlib.sha256()
        with open(filepath, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    def get_model_info(self, name):
        return self.registry.get(name, None)


class InferenceLogger:

    def __init__(self, log_dir="inference_logs"):
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)

    def log(self, model_registry, input_data, predictions):

        timestamp = datetime.datetime.utcnow().isoformat()
        log_id = str(uuid.uuid4())

        log_record = {
            "log_id": log_id,
            "timestamp_utc": timestamp,
            "models": model_registry.registry,
            "input": input_data,
            "predictions": predictions
        }

        filename = os.path.join(
            self.log_dir,
            f"inference_{datetime.date.today()}_v1.jsonl"
        )

        with open(filename, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_record, ensure_ascii=False) + "\n")
