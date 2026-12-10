FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
RUN pip install --no-cache-dir 'pandas>=2.0,<3' 'streamlit>=1.32,<2'
COPY lstm-next-basket-recommendation/src/experiment_report.py src/experiment_report.py
COPY lstm-next-basket-recommendation/src/benchmark_app.py src/benchmark_app.py
COPY lstm-next-basket-recommendation/outputs/results.csv outputs/results.csv
COPY lstm-next-basket-recommendation/outputs/training_loss.csv outputs/training_loss.csv
COPY lstm-next-basket-recommendation/outputs/phase4_test_metrics.csv outputs/phase4_test_metrics.csv
COPY lstm-next-basket-recommendation/outputs/phase4_paired_ci.csv outputs/phase4_paired_ci.csv
COPY lstm-next-basket-recommendation/outputs/phase6_segment_ci.csv outputs/phase6_segment_ci.csv
RUN useradd -m analyst
USER analyst
EXPOSE 10000
CMD ["sh","-c","exec streamlit run src/benchmark_app.py --server.address 0.0.0.0 --server.port ${PORT:-10000} --server.headless true --browser.gatherUsageStats false"]
