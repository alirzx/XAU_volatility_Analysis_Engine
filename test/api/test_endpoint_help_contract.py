from src.api.routers.help import endpoint_help


def test_endpoint_help_documents_auth_and_core_routes():
    payload = endpoint_help()

    assert payload["authentication"]["header"] == "X-API-Key"

    documented = {
        (endpoint["method"], endpoint["path"])
        for group in payload["groups"]
        for endpoint in group["endpoints"]
    }

    assert ("GET", "/health") in documented
    assert ("GET", "/help/endpoints") in documented
    assert ("GET", "/registry/champion") in documented
    assert ("POST", "/admin/registry/promote") in documented
    assert ("GET", "/market/provider/status") in documented
    assert ("POST", "/market/buffer/refresh") in documented
    assert ("POST", "/forecast/live") in documented
    assert ("GET", "/forecast/stream") in documented
    assert ("POST", "/predict/from-candles") in documented
    assert ("POST", "/predict/sequence-index") in documented
