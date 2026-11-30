FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Set INSTALL_AZURE=true to include the Azure Service Bus broker.
ARG INSTALL_AZURE=false
COPY requirements.txt requirements-azure.txt ./
RUN if [ "$INSTALL_AZURE" = "true" ]; then pip install -r requirements-azure.txt; \
    else pip install -r requirements.txt; fi

RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data && chown appuser:appuser /app/data

COPY --chown=appuser:appuser app ./app

USER appuser
VOLUME ["/app/data"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/health').status==200 else 1)"

# The worker image is the same: override with `python -m app.worker`.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
