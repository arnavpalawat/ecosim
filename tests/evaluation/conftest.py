def pytest_configure(config):
    config.addinivalue_line("markers", "slow: runs the edit guard or drives many pages (minutes); still part of the full suite")
