import os

os.environ.setdefault("MWIND_IEM_PAUSE_S", "0")  # tests must not sleep between faked IEM requests

def pytest_configure(config):
    config.addinivalue_line("markers", "net: calls public web services")
    config.addinivalue_line("markers", "hysplit: needs a HYSPLIT install and a test met file")
    config.addinivalue_line("markers", "oracle: needs Rscript and the openair cache library")
