"""
Entry point to start the Multi-Temporal Field Index Visualizer Web Application.
"""

from app import launch_web_server

if __name__ == "__main__":
    server = launch_web_server(port=8080, open_browser=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping web server. Goodbye!")
        server.server_close()
