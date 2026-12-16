#pragma once

namespace wse2opt {

// Installs multi-core parallelization hooks for rglScene::frameMove (0x2f7c70)
// and deterministic two-phase rglParticleSystem::frameMove (0x2ca1f0).
bool InstallSceneFrameMoveHooks();

// Logs cumulative rglScene::frameMove parallel execution statistics at shutdown.
void LogSceneFrameMoveStats();

} // namespace wse2opt
