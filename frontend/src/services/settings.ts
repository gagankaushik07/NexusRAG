import { api } from './documents'

export interface WorkspaceSettings {
  workspace_name: string
  default_top_k: number
  ai_provider: string
  ai_model: string | null
  ai_temperature: number
  ai_configured: boolean
  app_version: string
}

export interface WorkspaceSettingsUpdate {
  workspace_name: string
  default_top_k: number
}

export async function getWorkspaceSettings(): Promise<WorkspaceSettings> {
  const response = await api.get<WorkspaceSettings>('/settings/')
  return response.data
}

export async function updateWorkspaceSettings(
  update: WorkspaceSettingsUpdate,
): Promise<WorkspaceSettings> {
  const response = await api.patch<WorkspaceSettings>('/settings/', update)
  return response.data
}
