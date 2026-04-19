import { z } from "zod";

export const AgentProviderSchema = z.object({
  organization: z.string(),
  url: z.string().nullable().optional(),
});

export const AgentCapabilitiesSchema = z.object({
  streaming: z.boolean().optional(),
  pushNotifications: z.boolean().optional(),
  stateTransitionHistory: z.boolean().optional(),
});

export const AgentAuthenticationSchema = z.object({
  schemes: z.array(z.string()),
  credentials: z.string().nullable().optional(),
});

export const AgentSkillSchema = z.object({
  id: z.string(),
  name: z.string(),
  description: z.string().nullable().optional(),
  tags: z.array(z.string()).nullable().optional(),
  examples: z.array(z.string()).nullable().optional(),
  inputModes: z.array(z.string()).nullable().optional(),
  outputModes: z.array(z.string()).nullable().optional(),
});

export const AgentCardSchema = z.object({
  name: z.string(),
  description: z.string().nullable().optional(),
  url: z.string(),
  provider: AgentProviderSchema.nullable().optional(),
  version: z.string(),
  documentationUrl: z.string().nullable().optional(),
  capabilities: AgentCapabilitiesSchema,
  authentication: AgentAuthenticationSchema.nullable().optional(),
  defaultInputModes: z.array(z.string()).optional(),
  defaultOutputModes: z.array(z.string()).optional(),
  skills: z.array(AgentSkillSchema),
});
