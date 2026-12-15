#include <mujoco/mujoco.h>
#include <stddef.h>
#include <string.h>

void* hc_mj_load_xml(const char* xml_path, char* err_buf, int err_sz) {
    return (void*)mj_loadXML(xml_path, NULL, err_buf, err_sz);
}

void hc_mj_free_model(void* m) {
    if (m != NULL) {
        mj_deleteModel((mjModel*)m);
    }
}

void* hc_mj_make_data(const void* m) {
    return (void*)mj_makeData((const mjModel*)m);
}

void hc_mj_free_data(void* d) {
    if (d != NULL) {
        mj_deleteData((mjData*)d);
    }
}

int hc_mj_nq(const void* m) { return ((const mjModel*)m)->nq; }
int hc_mj_nv(const void* m) { return ((const mjModel*)m)->nv; }
int hc_mj_nu(const void* m) { return ((const mjModel*)m)->nu; }
double hc_mj_timestep(const void* m) { return ((const mjModel*)m)->opt.timestep; }

static inline void hc_write_obs(const mjData* d, double* obs_out) {
    // Gymnasium HalfCheetah-v4: qpos[1..9] (8) + qvel[0..9] (9) = 17
    for (int i = 0; i < 8; i++) {
        obs_out[i] = d->qpos[i + 1];
    }
    for (int i = 0; i < 9; i++) {
        obs_out[8 + i] = d->qvel[i];
    }
}

void hc_mj_reset(
    const void* m_ptr,
    void* d_ptr,
    const double* qpos_noise,
    const double* qvel_noise,
    double* obs_out
) {
    const mjModel* m = (const mjModel*)m_ptr;
    mjData* d = (mjData*)d_ptr;
    mj_resetData(m, d);
    for (int i = 0; i < 9; i++) {
        d->qpos[i] = m->qpos0[i] + qpos_noise[i];
    }
    for (int i = 0; i < 9; i++) {
        d->qvel[i] = qvel_noise[i];
    }
    mj_forward(m, d);
    hc_write_obs(d, obs_out);
}

double hc_mj_step(
    const void* m_ptr,
    void* d_ptr,
    const double* action,
    int frame_skip,
    double* obs_out
) {
    const mjModel* m = (const mjModel*)m_ptr;
    mjData* d = (mjData*)d_ptr;
    const double x_before = d->qpos[0];
    for (int i = 0; i < 6; i++) {
        d->ctrl[i] = action[i];
    }
    for (int f = 0; f < frame_skip; f++) {
        mj_step(m, d);
    }
    const double x_after = d->qpos[0];
    const double dt = (double)frame_skip * m->opt.timestep;
    const double x_vel = (x_after - x_before) / dt;
    double ctrl_sq = 0.0;
    for (int i = 0; i < 6; i++) {
        ctrl_sq += action[i] * action[i];
    }
    hc_write_obs(d, obs_out);
    return x_vel - 0.1 * ctrl_sq;
}
