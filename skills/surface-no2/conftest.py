def pytest_configure(config):
    config.addinivalue_line("markers", "data: needs the training data folder in env SNO2_DATA")
    config.addinivalue_line("markers", "net: calls public web services")
