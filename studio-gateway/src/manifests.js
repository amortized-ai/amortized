// Per-user provisioning artifacts for the RHOAI hybrid deployment.
//
// The core stack (server + Postgres + enterprise-MLflow wiring) is installed by
// pulling the amortized Helm chart from OCI (see provision.js) — the chart is the
// single source of truth. This module builds only the pieces the chart cannot
// express:
//   - the per-user Helm values (including the sandboxed-Morty mTLS upstream, wired
//     through the chart's server.extra* hooks);
//   - the residual K8s objects the gateway applies directly (the namespace, the
//     openshell client-cert Secret the server mounts, an optional SDG teacher-keys
//     Secret, a per-user GPU quota).
// The per-user OpenShell egress rule (the user's MCP host) is applied by the
// provisioner via `openshell policy update` (provision.js), not templated here.

const fs = require('fs');
const path = require('path');

// Enterprise MLflow (kubernetes-namespaced auth): workspace == namespace, so the
// chart derives it from .Values.namespace; we only pass the tracking URI here.
const MLFLOW_TRACKING_URI = process.env.SHARED_MLFLOW_TRACKING_URI || '';

// The dir where the gateway mounts the openshell client cert (used both to stamp the
// per-user secret and as the in-server mount path for the mTLS upstream).
const OPENSHELL_MTLS_DIR = process.env.OPENSHELL_MTLS_DIR || '/etc/openshell-mtls';

// Optional overrides passed through to the chart.
const SERVER_IMAGE_TAG = process.env.AMORTIZED_SERVER_IMAGE_TAG || '';
// Optional job-image tag, forwarded into the per-user server env (AMORTIZED_JOB_IMAGE_TAG) so the
// server dispatches the pinned amortized-CI job images (eval, data-designer/SDG, document) as
// <registry>/<name>:<tag>. Empty => the server's default (:latest).
const JOB_IMAGE_TAG = process.env.AMORTIZED_JOB_IMAGE_TAG || '';
// The training image is built upstream (training-hub), not per amortized commit, so it has its own
// tag (AMORTIZED_TRAINING_IMAGE_TAG) — pin a published version (e.g. 0.1.0) independently.
const TRAINING_IMAGE_TAG = process.env.AMORTIZED_TRAINING_IMAGE_TAG || '';
// SDG teacher keys: a dir of provider-env-name files (e.g. OPENAI_API_KEY) the
// gateway mounts and stamps into each user ns as `amortized-teacher-keys`, then
// references via the chart's teacherKeys.existingSecret. Empty => no teacher keys.
const TEACHER_KEYS_DIR = process.env.TEACHER_KEYS_DIR || '';
const TEACHER_KEYS_SECRET = 'amortized-teacher-keys';
// The per-user BYOK model key is stamped into this Secret (provider env-var name ->
// key) in the user ns and referenced via the chart's teacherKeys.existingSecret, so
// the SAME key powers the server's model catalog (list_models + SDG teacher) as well
// as Morty. Created by the provisioner (provision.js), not from a mounted dir.
const MODEL_KEY_SECRET = 'amortized-model-key';
const GPU_PER_USER = process.env.GPU_PER_USER || '1';
// The server's in-process GPU budget mirrors the per-user GPU ResourceQuota (gpuQuota)
// so it queues GPU jobs to fit the quota instead of dispatching them to fail on it.
// Validate once as a whole non-negative integer (keep an explicit "0" as 0; default a
// malformed value to 1), and drive BOTH the budget and the quota from it so they never
// diverge — parseInt("2gpu") would otherwise set budget=2 while the quota stayed "2gpu".
const GPU_BUDGET = /^(0|[1-9]\d*)$/.test(GPU_PER_USER) ? Number(GPU_PER_USER) : 1;

// Eval Hub (optional): a multi-tenant Hub installed or reused by the deployer. When set, each
// new user namespace is labelled a Hub tenant, so the TrustyAI operator (RHOAI 3.6) creates the
// Hub's job ServiceAccount, its RBAC and the MLflow CA bundle there, and the server sends
// evaluations to the Hub. Hub jobs stage datasets in S3, so the user's stack also gets its own
// MinIO. Empty EVALHUB_URL => evaluations run on the native engine.
const EVALHUB_URL = process.env.EVALHUB_URL || '';
const EVALHUB_NAME = process.env.EVALHUB_NAME || 'evalhub';
const EVALHUB_NAMESPACE = process.env.EVALHUB_NAMESPACE || '';
// Verifies the Hub's TLS certificate. The Hub's serving cert is signed by the service CA, which
// OpenShift publishes in every namespace.
const EVALHUB_CA_CONFIGMAP = process.env.EVALHUB_CA_CONFIGMAP || 'openshift-service-ca.crt';
const EVALHUB_TENANT_LABEL = 'evalhub.trustyai.opendatahub.io/tenant';
// The chart's MinIO image default is no longer publicly pullable; the deployer pins one.
const MINIO_IMAGE = process.env.MINIO_IMAGE || '';
const MINIO_SIZE = process.env.MINIO_SIZE || '20Gi';
const MINIO_ROOT_USER = 'amortized';
// Per-user MinIO root password, generated once by the provisioner (provision.js).
const MINIO_ROOT_SECRET = 'amortized-minio-root';
// Both are needed: the namespace names the job ServiceAccount the operator creates.
const HUB_ENABLED = Boolean(EVALHUB_URL && EVALHUB_NAMESPACE);
if (EVALHUB_URL && !EVALHUB_NAMESPACE) {
  console.error('EVALHUB_URL is set without EVALHUB_NAMESPACE; Eval Hub stays off for new users');
}
// The operator's name for that ServiceAccount (`<hub>-<hub namespace>-job`); the chart binds it
// to the user's MLflow workspace.
function hubJobServiceAccount() {
  return `${EVALHUB_NAME}-${EVALHUB_NAMESPACE}-job`;
}

const labels = { app: 'amortized', 'app.kubernetes.io/managed-by': 'studio-gateway' };

function slugFor(ns) {
  return ns.replace(/^amz-/, '');
}
function mortyName(ns) {
  // OpenShell caps sandbox names at 19 chars. Derive from the ns's stable hash suffix
  // (the last '-' segment, e.g. amz-esivaram-c1769b02 -> morty-c1769b02) so the name
  // stays short + unique regardless of the readable slug length.
  return `morty-${ns.split('-').pop()}`;
}
// The Host the OpenShell gateway routes to this sandbox's opencode :4096.
function mortyHost(ns) {
  return `default--${mortyName(ns)}--opencode.openshell.localhost`;
}
function sanitizeLabel(v) {
  return String(v).toLowerCase().replace(/[^a-z0-9._-]/g, '-').slice(0, 63);
}
function mtlsCertsPresent() {
  return fs.existsSync(path.join(OPENSHELL_MTLS_DIR, 'tls.crt'));
}

/**
 * Helm values for a per-user enterprise install into `ns`
 * (namespace == workspace == jobsNamespace). The gateway creates the namespace
 * itself (createNamespaces:false) — the chart would otherwise render two identical
 * Namespace objects when namespace == jobsNamespace.
 * @param {object} opts
 * @param {boolean} opts.mortyEnabled  wire the sandboxed-Morty mTLS upstream
 * @param {string}  opts.gatewayIP     OpenShell gateway ClusterIP (resolved at runtime)
 * @param {boolean} opts.hasModelKey   wire the per-user BYOK key into the server env
 *                                     (via teacherKeys) so list_models + SDG teacher work
 * @param {string}  opts.minioPassword the user's MinIO root password; with Eval Hub on, the
 *                                     stack gets its own MinIO as the Hub staging bucket
 */
function userValues(ns, { mortyEnabled = false, gatewayIP = '', hasModelKey = false, minioPassword = '' } = {}) {
  const values = {
    namespace: ns,
    jobsNamespace: ns,
    createNamespaces: false,
    security: { runAsNonRoot: true },
    // Per-user Postgres (app DB) stays bundled; app S3/MinIO is unused under
    // enterprise MLflow (jobs log through the MLflow artifact proxy, AD-3), unless
    // Eval Hub is on (below).
    dataStores: { bundled: true },
    minio: { bundled: false },
    mlflow: { enterprise: { enabled: true }, trackingUri: MLFLOW_TRACKING_URI },
    // The worker's GPU budget mirrors this user's gpu-quota (GPU_PER_USER); see gpuQuota().
    server: { gpuBudget: GPU_BUDGET },
    // Morty is the OpenShell sandbox; Studio is served by the gateway itself.
    opencode: { enabled: false },
    studio: { enabled: false },
  };
  if (mortyEnabled) {
    // Sandboxed-Morty mTLS upstream, injected via the chart's server.extra* hooks.
    const host = mortyHost(ns);
    Object.assign(values.server, {
      hostAliases: [{ ip: gatewayIP, hostnames: [host] }],
      extraEnv: [
        { name: 'AMORTIZED_AGENT_UPSTREAM_URL', value: `https://${host}:8080` },
        { name: 'AMORTIZED_AGENT_UPSTREAM_CLIENT_CERT', value: `${OPENSHELL_MTLS_DIR}/tls.crt` },
        { name: 'AMORTIZED_AGENT_UPSTREAM_CLIENT_KEY', value: `${OPENSHELL_MTLS_DIR}/tls.key` },
        { name: 'AMORTIZED_AGENT_UPSTREAM_CA_BUNDLE', value: `${OPENSHELL_MTLS_DIR}/ca.crt` },
      ],
      extraVolumes: [{ name: 'openshell-mtls', secret: { secretName: 'openshell-client-tls' } }],
      extraVolumeMounts: [{ name: 'openshell-mtls', mountPath: OPENSHELL_MTLS_DIR, readOnly: true }],
    });
  }
  // Forward the image-tag overrides into the server env (creating the server block if Morty is
  // off), so the server dispatches pinned job backends. The training image is on a separate
  // lifecycle, so it carries its own tag. Appends to any mTLS extraEnv above.
  const tagEnv = [
    ...(JOB_IMAGE_TAG ? [{ name: 'AMORTIZED_JOB_IMAGE_TAG', value: JOB_IMAGE_TAG }] : []),
    ...(TRAINING_IMAGE_TAG ? [{ name: 'AMORTIZED_TRAINING_IMAGE_TAG', value: TRAINING_IMAGE_TAG }] : []),
  ];
  if (tagEnv.length) {
    values.server = values.server || {};
    values.server.extraEnv = [...(values.server.extraEnv || []), ...tagEnv];
  }
  // The per-user BYOK key (stamped into MODEL_KEY_SECRET) powers the server's model
  // catalog too; fall back to a deployment-level mounted teacher-keys dir otherwise.
  if (hasModelKey) values.teacherKeys = { existingSecret: MODEL_KEY_SECRET };
  else if (TEACHER_KEYS_DIR) values.teacherKeys = { existingSecret: TEACHER_KEYS_SECRET };
  if (SERVER_IMAGE_TAG) values.images = { server: { tag: SERVER_IMAGE_TAG } };
  if (HUB_ENABLED) {
    if (!minioPassword) throw new Error('Eval Hub is on but no MinIO password was given');
    values.evalhub = {
      url: EVALHUB_URL,
      caConfigMap: EVALHUB_CA_CONFIGMAP,
      operator: { name: EVALHUB_NAME, jobServiceAccount: hubJobServiceAccount() },
    };
    // The chart creates the staging bucket (s3.bucket) in this MinIO.
    values.minio = {
      bundled: true,
      rootUser: MINIO_ROOT_USER,
      rootPassword: minioPassword,
      persistence: { size: MINIO_SIZE },
      ...(MINIO_IMAGE ? { image: MINIO_IMAGE } : {}),
    };
  }
  return values;
}

function namespaceManifest(ns, user) {
  return {
    apiVersion: 'v1',
    kind: 'Namespace',
    metadata: {
      name: ns,
      labels: {
        ...labels,
        'amortized.ai/owner': sanitizeLabel(user),
        ...(HUB_ENABLED ? { [EVALHUB_TENANT_LABEL]: 'true' } : {}),
      },
      annotations: { 'amortized.ai/owner': user },
    },
  };
}

// The openshell client cert Secret, stamped into the user ns from the gateway's
// own mounted copy, so the server can present it for mTLS to the sandbox gateway.
function openshellTlsSecret(ns) {
  const read = (f) => fs.readFileSync(path.join(OPENSHELL_MTLS_DIR, f)).toString('base64');
  return {
    apiVersion: 'v1',
    kind: 'Secret',
    metadata: { name: 'openshell-client-tls', namespace: ns, labels },
    type: 'Opaque',
    data: { 'tls.crt': read('tls.crt'), 'tls.key': read('tls.key'), 'ca.crt': read('ca.crt') },
  };
}

// Optional: stamp the SDG teacher-keys Secret from the gateway's mounted dir.
function teacherKeysSecret(ns) {
  // Skip when unset or the dir is not mounted — readdirSync would otherwise throw
  // ENOENT and fail provisioning for every user.
  if (!TEACHER_KEYS_DIR || !fs.existsSync(TEACHER_KEYS_DIR)) return null;
  const data = {};
  for (const f of fs.readdirSync(TEACHER_KEYS_DIR)) {
    if (f.startsWith('.')) continue;
    data[f] = fs.readFileSync(path.join(TEACHER_KEYS_DIR, f)).toString('base64');
  }
  return {
    apiVersion: 'v1',
    kind: 'Secret',
    metadata: { name: TEACHER_KEYS_SECRET, namespace: ns, labels },
    type: 'Opaque',
    data,
  };
}

// One GPU per user by default; tune per policy via GPU_PER_USER.
function gpuQuota(ns) {
  return {
    apiVersion: 'v1',
    kind: 'ResourceQuota',
    metadata: { name: 'gpu-quota', namespace: ns, labels },
    spec: { hard: { 'requests.nvidia.com/gpu': String(GPU_BUDGET), 'limits.nvidia.com/gpu': String(GPU_BUDGET) } },
  };
}

// Read access for the user themselves in their own namespace. Studio reaches Hub and MLflow
// through the user's server and this gateway, which act with their own service accounts. The
// RHOAI dashboard's Evaluations page (the Eval Hub UI) calls both with the user's own token,
// so without these the user's evaluations are invisible there. Read-only, so the page cannot
// cancel or rerun the server's jobs. `user` must be a name Kubernetes returned for the user's
// own token (provision.js ensureDashboardAccess), never one from proxy headers: those can carry
// a shortened name, and Kubernetes doesn't check that a bound name belongs to anyone.
const OWNER_EVALHUB_VIEW = 'amortized-owner-evalhub-view';
const OWNER_MLFLOW_VIEW = 'amortized-owner-mlflow-view';
const MLFLOW_VIEW_CLUSTER_ROLE = 'mlflow-operator-mlflow-view';
function ownerEvalHubAccess(ns, user) {
  const subjects = [{ kind: 'User', apiGroup: 'rbac.authorization.k8s.io', name: user }];
  return [
    {
      apiVersion: 'rbac.authorization.k8s.io/v1',
      kind: 'Role',
      metadata: { name: OWNER_EVALHUB_VIEW, namespace: ns, labels },
      rules: [
        // Lists the namespace among the user's projects in the dashboard.
        { apiGroups: [''], resources: ['namespaces'], resourceNames: [ns], verbs: ['get'] },
        // The page finds the Hub through the ConfigMap the operator puts in each tenant.
        { apiGroups: [''], resources: ['configmaps'], resourceNames: ['evalhub-discovery'], verbs: ['get'] },
        {
          apiGroups: ['trustyai.opendatahub.io'],
          resources: ['evaluations', 'collections', 'providers'],
          verbs: ['get', 'list'],
        },
      ],
    },
    {
      apiVersion: 'rbac.authorization.k8s.io/v1',
      kind: 'RoleBinding',
      metadata: { name: OWNER_EVALHUB_VIEW, namespace: ns, labels },
      roleRef: { apiGroup: 'rbac.authorization.k8s.io', kind: 'Role', name: OWNER_EVALHUB_VIEW },
      subjects,
    },
    // The page's MLflow run tab: the user's MLflow workspace is this namespace.
    {
      apiVersion: 'rbac.authorization.k8s.io/v1',
      kind: 'RoleBinding',
      metadata: { name: OWNER_MLFLOW_VIEW, namespace: ns, labels },
      roleRef: { apiGroup: 'rbac.authorization.k8s.io', kind: 'ClusterRole', name: MLFLOW_VIEW_CLUSTER_ROLE },
      subjects,
    },
  ];
}

// Objects the gateway applies directly, in dependency order (namespace first). The
// openshell client-cert secret is stamped only when the gateway has the certs mounted.
function residualObjects(ns, user) {
  return [
    namespaceManifest(ns, user),
    mtlsCertsPresent() ? openshellTlsSecret(ns) : null,
    gpuQuota(ns),
    teacherKeysSecret(ns),
  ].filter(Boolean);
}

module.exports = {
  userValues, residualObjects, ownerEvalHubAccess, mortyName, MODEL_KEY_SECRET, HUB_ENABLED,
  MINIO_ROOT_SECRET,
};
