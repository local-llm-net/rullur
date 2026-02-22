# Kubernetes Deployment

Deploy Rullur on Kubernetes for scalable, production-grade inference.

## Prerequisites

- Kubernetes cluster (1.24+)
- kubectl configured
- Container registry access
- NVIDIA GPU Operator (for GPU nodes)

## Basic Deployment

### Namespace

```yaml
# namespace.yaml
apiVersion: v1
kind: Namespace
metadata:
  name: rullur
```

### ConfigMap

```yaml
# configmap.yaml
apiVersion: v1
kind: ConfigMap
metadata:
  name: rullur-config
  namespace: rullur
data:
  config.toml: |
    [model]
    name = "llama-2-7b"
    architecture = "llama"

    [weights]
    path = "/models/llama-2-7b"
    format = "safetensors"

    [tokenizer]
    path = "/models/llama-2-7b/tokenizer.json"

    [runtime]
    backend = "cuda"
    max_batch_size = 8
    max_seq_len = 2048

    [server]
    host = "0.0.0.0"
    port = 8000
```

### Deployment

```yaml
# deployment.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rullur
  namespace: rullur
  labels:
    app: rullur
spec:
  replicas: 2
  selector:
    matchLabels:
      app: rullur
  template:
    metadata:
      labels:
        app: rullur
    spec:
      containers:
        - name: rullur
          image: your-registry/rullur:latest
          ports:
            - containerPort: 8000
              name: http
          volumeMounts:
            - name: config
              mountPath: /config
            - name: models
              mountPath: /models
              readOnly: true
          resources:
            limits:
              memory: "16Gi"
              nvidia.com/gpu: "1"
            requests:
              memory: "8Gi"
              cpu: "2"
          livenessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 120
            periodSeconds: 30
            timeoutSeconds: 10
          readinessProbe:
            httpGet:
              path: /health
              port: 8000
            initialDelaySeconds: 60
            periodSeconds: 10
            timeoutSeconds: 5
      volumes:
        - name: config
          configMap:
            name: rullur-config
        - name: models
          persistentVolumeClaim:
            claimName: rullur-models
```

### Service

```yaml
# service.yaml
apiVersion: v1
kind: Service
metadata:
  name: rullur
  namespace: rullur
spec:
  selector:
    app: rullur
  ports:
    - port: 8000
      targetPort: 8000
      name: http
  type: ClusterIP
```

### PersistentVolumeClaim

```yaml
# pvc.yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: rullur-models
  namespace: rullur
spec:
  accessModes:
    - ReadOnlyMany
  resources:
    requests:
      storage: 50Gi
  storageClassName: standard  # Adjust for your cluster
```

---

## Apply Manifests

```bash
# Create namespace
kubectl apply -f namespace.yaml

# Create config and PVC
kubectl apply -f configmap.yaml
kubectl apply -f pvc.yaml

# Deploy
kubectl apply -f deployment.yaml
kubectl apply -f service.yaml

# Verify
kubectl get pods -n rullur
kubectl get svc -n rullur
```

---

## Ingress

### NGINX Ingress

```yaml
# ingress.yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: rullur
  namespace: rullur
  annotations:
    nginx.ingress.kubernetes.io/proxy-body-size: "50m"
    nginx.ingress.kubernetes.io/proxy-read-timeout: "300"
    nginx.ingress.kubernetes.io/proxy-send-timeout: "300"
spec:
  ingressClassName: nginx
  rules:
    - host: rullur.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: rullur
                port:
                  number: 8000
```

### With TLS

```yaml
apiVersion: networking.k8s.io/v1
kind: Ingress
metadata:
  name: rullur
  namespace: rullur
  annotations:
    cert-manager.io/cluster-issuer: letsencrypt-prod
spec:
  ingressClassName: nginx
  tls:
    - hosts:
        - rullur.example.com
      secretName: rullur-tls
  rules:
    - host: rullur.example.com
      http:
        paths:
          - path: /
            pathType: Prefix
            backend:
              service:
                name: rullur
                port:
                  number: 8000
```

---

## Horizontal Pod Autoscaler

```yaml
# hpa.yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rullur
  namespace: rullur
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rullur
  minReplicas: 2
  maxReplicas: 10
  metrics:
    - type: Resource
      resource:
        name: cpu
        target:
          type: Utilization
          averageUtilization: 70
    - type: Resource
      resource:
        name: memory
        target:
          type: Utilization
          averageUtilization: 80
```

---

## GPU Scheduling

### Node Selector

```yaml
spec:
  template:
    spec:
      nodeSelector:
        nvidia.com/gpu.present: "true"
```

### Tolerations

```yaml
spec:
  template:
    spec:
      tolerations:
        - key: nvidia.com/gpu
          operator: Exists
          effect: NoSchedule
```

### GPU Resource Limits

```yaml
resources:
  limits:
    nvidia.com/gpu: "1"  # Request 1 GPU
```

### Multiple GPUs

```yaml
resources:
  limits:
    nvidia.com/gpu: "2"  # Request 2 GPUs
```

---

## ServiceMonitor (Prometheus)

```yaml
# servicemonitor.yaml
apiVersion: monitoring.coreos.com/v1
kind: ServiceMonitor
metadata:
  name: rullur
  namespace: rullur
  labels:
    app: rullur
spec:
  selector:
    matchLabels:
      app: rullur
  endpoints:
    - port: http
      path: /metrics
      interval: 15s
```

---

## Complete Kustomization

### kustomization.yaml

```yaml
apiVersion: kustomize.config.k8s.io/v1beta1
kind: Kustomization

namespace: rullur

resources:
  - namespace.yaml
  - configmap.yaml
  - pvc.yaml
  - deployment.yaml
  - service.yaml
  - ingress.yaml
  - hpa.yaml

images:
  - name: rullur
    newName: your-registry/rullur
    newTag: v1.0.0
```

### Apply with Kustomize

```bash
kubectl apply -k .
```

---

## Helm Chart Structure

For more complex deployments, consider creating a Helm chart:

```
rullur-chart/
├── Chart.yaml
├── values.yaml
├── templates/
│   ├── deployment.yaml
│   ├── service.yaml
│   ├── configmap.yaml
│   ├── ingress.yaml
│   ├── hpa.yaml
│   └── pvc.yaml
└── README.md
```

### values.yaml

```yaml
replicaCount: 2

image:
  repository: your-registry/rullur
  tag: latest
  pullPolicy: IfNotPresent

model:
  name: llama-2-7b
  architecture: llama
  path: /models/llama-2-7b

resources:
  limits:
    memory: 16Gi
    nvidia.com/gpu: 1
  requests:
    memory: 8Gi
    cpu: 2

autoscaling:
  enabled: true
  minReplicas: 2
  maxReplicas: 10
  targetCPUUtilization: 70

ingress:
  enabled: true
  host: rullur.example.com
  tls: true

persistence:
  size: 50Gi
  storageClass: standard
```

---

## Operations

### Rolling Update

```bash
# Update image
kubectl set image deployment/rullur rullur=your-registry/rullur:v1.1.0 -n rullur

# Watch rollout
kubectl rollout status deployment/rullur -n rullur

# Rollback if needed
kubectl rollout undo deployment/rullur -n rullur
```

### Scaling

```bash
# Manual scale
kubectl scale deployment/rullur --replicas=4 -n rullur

# View HPA status
kubectl get hpa -n rullur
```

### Debugging

```bash
# View pods
kubectl get pods -n rullur -o wide

# View logs
kubectl logs -f deployment/rullur -n rullur

# Exec into pod
kubectl exec -it deployment/rullur -n rullur -- /bin/bash

# Port forward for testing
kubectl port-forward svc/rullur 8000:8000 -n rullur
```

---

## Troubleshooting

### Pod Not Starting

```bash
# Check events
kubectl describe pod -l app=rullur -n rullur

# Check logs
kubectl logs -l app=rullur -n rullur --previous
```

### GPU Not Allocated

```bash
# Check GPU nodes
kubectl get nodes -l nvidia.com/gpu.present=true

# Check GPU resources
kubectl describe node <gpu-node-name> | grep -A5 "Allocated resources"

# Verify GPU operator
kubectl get pods -n gpu-operator
```

### PVC Not Bound

```bash
# Check PVC status
kubectl get pvc -n rullur

# Check storage class
kubectl get sc
```

### Health Check Failing

```bash
# Test health endpoint
kubectl exec -it deployment/rullur -n rullur -- curl localhost:8000/health

# Check readiness
kubectl get pods -n rullur -o wide
```

---

## Next Steps

- [Production](production.md) - Best practices
- [Monitoring](monitoring.md) - Observability
- [Performance Tuning](../performance/tuning.md) - Optimization
