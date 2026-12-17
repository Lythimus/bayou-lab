def pytest_configure(config):
    config.addinivalue_line("markers", "net: calls public web services")
    config.addinivalue_line("markers", "oracle: needs Rscript and the openair cache library")
