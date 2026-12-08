return {
  { key = 'gym_host', name = 'Gym IPC host', desc = 'TCP host of the Python BarEnv controller', type = 'string', def = '127.0.0.1' },
  { key = 'gym_port', name = 'Gym IPC port', desc = 'TCP port of the Python BarEnv controller', type = 'number', def = 0, min = 0, max = 65535, step = 1 },
  { key = 'gym_token', name = 'Gym IPC token', desc = 'Per-session authentication token', type = 'string', def = '' },
  { key = 'gym_cadence', name = 'Decision cadence (frames)', desc = 'Simulation frames between synchronous observations', type = 'number', def = 15, min = 1, max = 900, step = 1 },
  { key = 'gym_timeout_ms', name = 'IPC timeout (ms)', desc = 'Socket recv/send timeout in milliseconds', type = 'number', def = 60000, min = 1000, max = 600000, step = 1000 },
  { key = 'gym_include_defs', name = 'Include static defs', desc = 'Send full UnitDefs, WeaponDefs, and metal map on init', type = 'bool', def = true },
  { key = 'gym_factory_rally_compat', name = 'Factory rally compat', desc = 'Report factory cmd=0 while keeping production qlen (matches LuaUI)', type = 'bool', def = true },
}
