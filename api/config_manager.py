import os
import time
from dotenv import load_dotenv
from dataclasses import dataclass
from typing import Optional

def data_start_us() -> int:
    """The instant before which the tools show nothing, in microseconds; 0 without one. The runner sets it to the start of the
    load: what the application wrote or did while it was being installed is not part of the incident."""
    return int(os.environ.get("DATA_START_US") or 0)

def seconds_back(minutes: int, margin_s: int = 0) -> int:
    """The length of a window over the last `minutes`, cut at data_start_us plus `margin_s`."""
    return min(minutes * 60, max(1, int(time.time() - data_start_us() / 1e6) - margin_s))

@dataclass
class Config:
    target_namespace: str
    prometheus_url: str
    jaeger_url: str
    neo4j_uri: str
    neo4j_user: str
    neo4j_password: str
    trace_service_starting_point: str

class ConfigManager:
    _instance: Optional['ConfigManager'] = None
    _config: Optional[Config] = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        if self._config is None:
            # Load .env if it exists (for standalone use)
            # Environment variables already set take precedence (override=False)
            load_dotenv(override=False)
            self._load_config()
    
    def _load_config(self):
        """Load configuration from environment variables."""
        self._config = Config(
            target_namespace=os.environ.get("TARGET_NAMESPACE", "default"),
            prometheus_url=os.environ.get("PROMETHEUS_SERVER_URL", "http://localhost:9090"),
            jaeger_url=os.environ.get("JAEGER_URL", "http://localhost:16686"),
            neo4j_uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            neo4j_user=os.environ.get("NEO4J_USER", "neo4j"),
            neo4j_password=os.environ.get("NEO4J_PASSWORD", "neo4j"),
            trace_service_starting_point=os.environ.get("TRACE_SERVICE_STARTING_POINT", "frontend")
        )
    
    def refresh_config(self):
        """Refresh configuration from current environment variables."""
        self._load_config()
    
    @property
    def config(self) -> Config:
        if self._config is None:
            raise RuntimeError("Configuration not initialized")
        return self._config