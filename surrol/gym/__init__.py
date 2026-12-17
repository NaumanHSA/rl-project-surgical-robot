"""PORT: environment registration moved from gym to gymnasium. 50-step episodes as in SurRoL."""
from gymnasium.envs.registration import register, registry

_ENVS = {
    'NeedleReach-v0': 'surrol.tasks.needle_reach:NeedleReach',
    'GauzeRetrieve-v0': 'surrol.tasks.gauze_retrieve:GauzeRetrieve',
    'NeedlePick-v0': 'surrol.tasks.needle_pick:NeedlePick',
    'PegTransfer-v0': 'surrol.tasks.peg_transfer:PegTransfer',
    'NeedleRegrasp-v0': 'surrol.tasks.needle_regrasp_bimanual:NeedleRegrasp',
    'BiPegTransfer-v0': 'surrol.tasks.peg_transfer_bimanual:BiPegTransfer',
    'ECMReach-v0': 'surrol.tasks.ecm_reach:ECMReach',
    'MisOrient-v0': 'surrol.tasks.ecm_misorient:MisOrient',
    'StaticTrack-v0': 'surrol.tasks.ecm_static_track:StaticTrack',
}

for _id, _entry in _ENVS.items():
    if _id not in registry:
        register(id=_id, entry_point=_entry, max_episode_steps=50)
if 'ActiveTrack-v0' not in registry:
    register(id='ActiveTrack-v0', entry_point='surrol.tasks.ecm_active_track:ActiveTrack', max_episode_steps=500)
