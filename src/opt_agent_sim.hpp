#pragma once

namespace wse2opt {

// Wave 6 Agent Simulation Acceleration (100% lossless, single-thread & cache-coherent):
// 1. mbMission::updateAgentStatuses (0x1347b0): O(1) epoch-validated status matrix skip
// 2. mbAgent::updateWalkingEffects  (0x032390): Exact animation trigger-crossing precheck fast-path
// 3. mbAgent::aiUpdateBehavior (0x038780 crowd loop) + aiFindBestFilteredAgentNo (0x040d60)
//    + live updateMovement sync (0x0515a0):
//    L1d-resident live-coherent SoA human scan with 0-ULP 4-lane _mm_div_ps
bool InstallAgentSimHooks();
void LogAgentSimStats();

} // namespace wse2opt
