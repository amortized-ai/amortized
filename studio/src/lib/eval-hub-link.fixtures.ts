// What the RHOAI dashboard answered on a RHOAI 3.5.5 cluster with its Evaluations page turned on
// (disableLMEval set to false), trimmed to a few neighbouring keys. /api/config serves the
// OdhDashboardConfig merged with the dashboard's defaults (64 dashboardConfig keys there);
// /api/dsc/status is the DataScienceCluster status.

export const dashboardConfigPageOn = {
  apiVersion: "opendatahub.io/v1alpha",
  kind: "OdhDashboardConfig",
  metadata: { name: "odh-dashboard-config", namespace: "redhat-ods-applications" },
  spec: {
    dashboardConfig: {
      disableLMEval: false,
      disableModelRegistry: false,
      disableKServe: false,
      disablePipelines: false,
      disableTrustyBiasMetrics: false,
    },
  },
}

export const dscStatus = {
  phase: "Not Ready",
  release: { name: "OpenShift AI Self-Managed", version: "3.5.5" },
  components: {
    dashboard: { managementState: "Managed" },
    trustyai: { managementState: "Managed" },
  },
}

/** The same settings with the page left at the dashboard's default (off). */
export const dashboardConfigPageOff = {
  ...dashboardConfigPageOn,
  spec: {
    dashboardConfig: { ...dashboardConfigPageOn.spec.dashboardConfig, disableLMEval: true },
  },
}
