FROM pytorch/pytorch:2.8.0-cuda12.6-cudnn9-runtime
WORKDIR /workspace
COPY pyproject.toml /workspace/
COPY cpt_jepa /workspace/cpt_jepa
RUN pip install --no-cache-dir -e '.[dev]'
ENV PYTHONPATH=/workspace/third_party/ijepa:/workspace
CMD ["bash"]
