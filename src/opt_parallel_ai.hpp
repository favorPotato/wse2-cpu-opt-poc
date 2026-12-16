#pragma once

namespace wse2opt {

struct MbAgent;

bool InstallParallelAiPrepassHooks();
void OnMissionStartParallelAi();
void BumpParallelAiLocalEpoch();
void LogParallelAiStats();

// Fine-grained O(1) agent lifecycle notifications from opt_agent_rel / opt_script_vm hooks:
void NotifyParallelAiAgentDiedOrExited(MbAgent* ag);
void NotifyParallelAiAgentSpawnedOrTeleported(MbAgent* ag);
void NotifyParallelAiAgentMountChanged(MbAgent* ag);
void NotifyParallelAiCrouchChanged();

} // namespace wse2opt
