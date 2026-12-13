def pytest_configure(config):
    config.addinivalue_line("markers", "net: calls public web services")
