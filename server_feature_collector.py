import random

def collect_features(ip: str, login: str, password: str):
    """
    Dummy function to simulate feature collection from a server.
    Returns a list of 112 float features.
    """
    # In reality, you would connect to the server and read sensor/metrics
    features = [random.random() for _ in range(112)]
    return features

# For testing directly
if __name__ == "__main__":
    features = collect_features("dummy_ip", "dummy_login", "dummy_pass")
    print(f"Collected {len(features)} features: {features}")
