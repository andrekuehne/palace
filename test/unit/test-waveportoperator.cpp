// Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <complex>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <string>
#include <utility>
#include <vector>
#include <Eigen/Dense>
#include <fmt/format.h>
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include "fem/integrator.hpp"
#include "fem/mesh.hpp"
#include "fixtures.hpp"
#include "linalg/ksp.hpp"
#include "linalg/operator.hpp"
#include "linalg/vector.hpp"
#include "models/postoperator.hpp"
#include "models/spaceoperator.hpp"
#include "models/waveportoperator.hpp"
#include "test-helpers.hpp"
#include "utils/communication.hpp"
#include "utils/constants.hpp"
#include "utils/filesystem.hpp"
#include "utils/geodata.hpp"
#include "utils/iodata.hpp"

using namespace palace;
using namespace nlohmann;
using namespace Catch::Matchers;

namespace
{

// Mirror of LoadScaleParMesh2 in test-romoperator.cpp.
auto LoadScaleParMesh(IoData &iodata, MPI_Comm world_comm)
{
  std::vector<std::unique_ptr<Mesh>> mesh_;
  std::vector<std::unique_ptr<mfem::ParMesh>> mfem_mesh;
  auto smesh = mesh::Load(iodata, world_comm);
  if (iodata.model.Lc <= 0.0)
  {
    iodata.model.Lc = mesh::ComputeReferenceLength(smesh, world_comm);
  }
  iodata.NondimensionalizeInputs(smesh);
  mfem_mesh.push_back(mesh::Partition(iodata, std::move(smesh), world_comm));
  mesh::RefineMesh(iodata, mfem_mesh);
  for (auto &m : mfem_mesh)
  {
    mesh_.push_back(std::make_unique<Mesh>(std::move(m)));
  }
  return mesh_;
}

json LoadCpwWaveConfig()
{
  // The cpw example config and mesh are installed under the test data directory via the
  // regression fixtures (which symlink to examples/cpw and are dereferenced on install).
  auto cpw_dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "cpw";
  auto config_path = cpw_dir / "cpw_wave_uniform.json";

  // Override Mesh to absolute so the relative mesh reference resolves regardless of cwd.
  std::ifstream f(config_path);
  REQUIRE(f.good());
  json setup = json::parse(f, /*cb=*/nullptr, /*allow_exceptions=*/true,
                           /*ignore_comments=*/true);
  auto mesh_rel = setup["Model"]["Mesh"].get<std::string>();
  setup["Model"]["Mesh"] = (cpw_dir / mesh_rel).string();
  // Avoid writing any postprocessing output during unit tests.
  setup["Problem"]["Output"] = "";
  return setup;
}

// Dielectric-slab-loaded rectangular guide (see the iris_filter regression fixture). Its
// hybrid/LSM port mode has a frequency-rotating transverse shape, so the modal correction
// is genuinely multi-vector -- the case exercised by ModalCorrectionRotationSubspace below.
json LoadIrisWaveConfig()
{
  auto iris_dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "iris_filter";
  std::ifstream f(iris_dir / "driven_wave_synth.json");
  REQUIRE(f.good());
  json setup = json::parse(f, /*cb=*/nullptr, /*allow_exceptions=*/true,
                           /*ignore_comments=*/true);
  auto mesh_rel = setup["Model"]["Mesh"].get<std::string>();
  setup["Model"]["Mesh"] = (iris_dir / mesh_rel).string();
  setup["Problem"]["Output"] = "";
  return setup;
}

// The S-parameters between the wave ports, each with its index as the excitation, from a
// solve with GMRES to 1e-10, preconditioned with a sparse direct solve of the system
// without the low-rank terms of the ports.
Eigen::MatrixXcd SolveWavePortSParameters(IoData &iodata, SpaceOperator &space_op,
                                          double omega)
{
  auto K = space_op.GetStiffnessMatrix<ComplexOperator>(Operator::DIAG_ONE);
  auto C = space_op.GetDampingMatrix<ComplexOperator>(Operator::DIAG_ZERO);
  auto M = space_op.GetMassMatrix<ComplexOperator>(Operator::DIAG_ZERO);
  auto A2 = space_op.GetExtraSystemOperator(omega, Operator::DIAG_ZERO);
  auto A = space_op.GetSystemMatrix(
      std::complex<double>(1.0, 0.0), std::complex<double>(0.0, omega),
      std::complex<double>(-omega * omega, 0.0), K.get(), C.get(), M.get(), A2.get());
  auto P = space_op.GetPreconditionerMatrix<ComplexOperator>(
      std::complex<double>(1.0, 0.0), std::complex<double>(0.0, omega),
      std::complex<double>(-omega * omega, 0.0), omega);
  ComplexKspSolver ksp(iodata, space_op.GetNDSpaces(), &space_op.GetH1Spaces());
  ksp.SetOperators(*A, *P);
  const auto &wp_op = space_op.GetWavePortOp();
  const int num_ports = static_cast<int>(wp_op.Size());
  Eigen::MatrixXcd S(num_ports, num_ports);
  for (int j = 0; j < num_ports; j++)
  {
    ComplexVector RHS;
    RHS.UseDevice(true);
    REQUIRE(space_op.GetExcitationVector(j + 1, omega, RHS));
    ComplexVector e(RHS.Size());
    e.UseDevice(true);
    e = 0.0;
    ksp.Mult(RHS, e);
    GridFunction E(space_op.GetNDSpace(), true);
    E.Real().SetFromTrueDofs(e.Real());
    E.Imag().SetFromTrueDofs(e.Imag());
    for (int i = 0; i < num_ports; i++)
    {
      S(i, j) = wp_op.GetPort(i + 1).GetSParameter(E) - ((i == j) ? 1.0 : 0.0);
    }
  }
  return S;
}

}  // namespace

// Verify the factorisation invariant
//   A2(ω) v  ==  Σ_p i·k_{n,p}(ω) · M_{μ⁻¹,p} v   (as ND-vector actions),
// where A2(ω) is `GetExtraSystemMatrix(ω)` (the wave-port contribution; cf.
// WavePortOperator::AddExtraSystemBdrCoefficients), M_{μ⁻¹,p} is the per-port boundary
// mass returned by `GetWavePortBoundaryMassMatrix(p)`, and k_{n,p}(ω) is the complex
// propagation constant of the (lossy) cpw port mode. The identity must hold at every ω
// since both sides assemble the same bilinear form, with the only ω-dependent factor being
// the scalar k_{n,p}(ω).
TEST_CASE("WavePortOperator-BoundaryMassFactorisation",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  const auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);

  // Per-port boundary masses (ω-independent).
  std::vector<int> port_idxs;
  std::vector<std::unique_ptr<ComplexOperator>> Mwp_p;
  for (const auto &[idx, data] : wp_op)
  {
    auto Mp =
        space_op.GetWavePortBoundaryMassMatrix<ComplexOperator>(idx, Operator::DIAG_ZERO);
    REQUIRE(Mp);  // CPW waveport boundaries should produce non-empty operators.
    port_idxs.push_back(idx);
    Mwp_p.push_back(std::move(Mp));
  }

  // Drive the random-vector check at three frequencies inside the configured sweep band.
  // Use Nondimensionalize since the SpaceOperator works in internal units.
  std::vector<double> omega_GHz = {3.0, 7.0, 14.0};
  std::vector<double> omega_nd;
  omega_nd.reserve(omega_GHz.size());
  for (double f_GHz : omega_GHz)
  {
    omega_nd.push_back(2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(f_GHz));
  }

  // Random ND-vector for action comparison.
  ComplexVector v(Mwp_p.front()->Width());
  v.UseDevice(true);
  linalg::SetRandom(comm, v);

  ComplexVector y_lhs(v.Size()), y_rhs(v.Size()), tmp(v.Size());
  y_lhs.UseDevice(true);
  y_rhs.UseDevice(true);
  tmp.UseDevice(true);

  for (double omega : omega_nd)
  {
    // LHS: A2(ω) acting on v. A2 encodes the wave-port term i·k_n·M as −Im{k_n}·M in fbr
    // (real part of the bilinear form) and Re{k_n}·M in fbi (imaginary part).
    auto A2 = space_op.GetExtraSystemMatrix<ComplexOperator>(omega, Operator::DIAG_ZERO);
    REQUIRE(A2);
    y_lhs = 0.0;
    A2->Mult(v, y_lhs);

    // RHS: Σ_p i·k_{n,p}(ω) · M_{μ⁻¹,p} v. The M_p we built lives in the imaginary part,
    // so its action is i·M_p v, to be multiplied by the complex scalar k_n.
    y_rhs = 0.0;
    for (std::size_t i = 0; i < port_idxs.size(); i++)
    {
      const std::complex<double> kn =
          space_op.GetWavePortOp().GetWavePortKn(port_idxs[i], omega);
      tmp = 0.0;
      Mwp_p[i]->Mult(v, tmp);
      // tmp is a ComplexOperator action on a complex v; Mwp_p is purely imaginary, so its
      // action multiplies the input by i times the real boundary-mass action. Adding the
      // ports together and scaling by kn gives the Σ form above.
      // y_rhs += kn * tmp
      linalg::AXPY(kn, tmp, y_rhs);
    }

    // Compare actions. Tolerance accounts for finite-precision matrix assembly &
    // reductions across MPI ranks.
    ComplexVector diff(v.Size());
    diff.UseDevice(true);
    diff = y_lhs;
    linalg::AXPY(std::complex<double>(-1.0, 0.0), y_rhs, diff);
    double rel_err =
        linalg::Norml2(comm, diff) / std::max(linalg::Norml2(comm, y_lhs), 1e-300);

    // Tolerance accounts for floating-point matrix assembly and MPI reductions; the
    // identity is algebraic, but the two sides take slightly different code paths
    // (Σ over per-port operator-vector products vs. one fused boundary form), so the
    // sum-of-products of order N ND-DoFs accumulates O(N·ε) noise. Empirically the
    // residual is ~1e-11 across the cpw_wave_uniform test sweep band.
    CAPTURE(omega, rel_err);
    CHECK(rel_err < 1.0e-10);
  }
}

// Verify the applied wave-port operator (the sparse local boundary mass i·k_n·M plus the
// modal correction W = Σ_p (W_full − W_scalar)) is matched to its own mode. Applied to the
// parent-space modal field e_p of the excited port, it must reproduce the injected boundary
// term −iω·s_full,p, which is half the driven excitation vector (RHS₂ = −2iω·s_full,p, cf.
// AddExcitationBdrCoefficients): the enforced operator and the excitation share the same
// full modal n×H response, so the port is reflectionless for its own mode. On the mode the
// mass action i·k_n·M·e = −iω·s_scalar,p cancels the −W_scalar term, leaving the full n×H.
TEST_CASE("WavePortOperator-ModalCorrectionMatchedMode",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);

  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);

  // The full applied wave-port operator: sparse local mass i·k_n·M plus the modal
  // correction (no Floquet ports here). This also triggers the per-port mode/reaction solve
  // at omega.
  auto W = space_op.GetExtraSystemOperator(omega, Operator::DIAG_ZERO);
  REQUIRE(W);

  auto &nd_fespace = space_op.GetNDSpace();
  const auto &mesh = *nd_fespace.Get().GetParMesh();
  int bdr_attr_max = mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0;
  const int n = nd_fespace.GetTrueVSize();

  // Locate the excited port (Excitation == 1 in the cpw config).
  int exc_idx = 0;
  for (const auto &[idx, data] : wp_op)
  {
    if (data.HasExcitation())
    {
      exc_idx = data.excitation;
      break;
    }
  }
  REQUIRE(exc_idx != 0);

  // Reconstruct the excited port's modal field on the parent ND space (its tangential trace
  // over the port boundary; zero elsewhere), from the same mode-field coefficient used for
  // S-projection. sᵀe only samples e on the port boundary, so essential/interior dofs of e
  // do not affect W·e.
  ComplexVector e(n);
  e.UseDevice(true);
  e = 0.0;
  for (const auto &[idx, data] : wp_op)
  {
    if (data.excitation != exc_idx)
    {
      continue;
    }
    mfem::Array<int> marker = mesh::AttrToMarker(bdr_attr_max, data.GetAttrList());
    auto er = data.GetModeFieldCoefficientReal();
    auto ei = data.GetModeFieldCoefficientImag();
    mfem::ParGridFunction e_gf_r(&nd_fespace.Get()), e_gf_i(&nd_fespace.Get());
    e_gf_r = 0.0;
    e_gf_i = 0.0;
    e_gf_r.ProjectBdrCoefficientTangent(*er, marker);
    e_gf_i.ProjectBdrCoefficientTangent(*ei, marker);
    e_gf_r.GetTrueDofs(e.Real());
    e_gf_i.GetTrueDofs(e.Imag());
    break;
  }

  // (i·k_n·M + W)·e should equal −iω·s_full for the excited port. The excitation vector
  // RHS₂ = −2iω·√2·s_full is that of the incident wave, which is √2 times the unit-overlap
  // mode so that it carries unit time-averaged power (see
  // WavePortOperator::AddExcitationBdrCoefficients).
  ComplexVector We(n), rhs(n), expected(n), diff(n);
  We.UseDevice(true);
  rhs.UseDevice(true);
  expected.UseDevice(true);
  diff.UseDevice(true);
  We = 0.0;
  W->Mult(e, We);

  rhs = 0.0;
  bool nnz = space_op.GetExcitationVector2(exc_idx, omega, rhs);
  REQUIRE(nnz);
  expected = 0.0;
  linalg::AXPY(std::complex<double>(0.5 / electromagnetics::UnitPowerAmplitude(true), 0.0),
               rhs, expected);

  diff = We;
  linalg::AXPY(std::complex<double>(-1.0, 0.0), expected, diff);
  double rel_err =
      linalg::Norml2(comm, diff) / std::max(linalg::Norml2(comm, expected), 1e-300);
  CAPTURE(omega, rel_err);
  // The identity is exact in the FE space up to (i) interpolation of the mode-field
  // coefficient (ProjectBdrCoefficientTangent) versus the linear-form assembly of s, (ii)
  // the submesh-vs-parent reaction consistency (R vs sᵀe), (iii) the cancellation of the
  // sparse local-mass modal action against the −W_scalar term (assembled via different code
  // paths), and (iv) MPI reductions.
  CHECK(rel_err < 1.0e-8);

  // The stored mode has unit overlap, not 1 W. Construct the 1-W incident wave
  // explicitly and test the assembled source's work, without using the amplitude helper.
  ComplexVector incident(e);
  incident *= std::numbers::sqrt2;
  const double source_power = std::abs(linalg::Dot(comm, incident, rhs)) / (4.0 * omega);
  CHECK_THAT(iodata.units.Dimensionalize<Units::ValueType::POWER>(source_power),
             WithinRel(1.0, 1.0e-8));
  GridFunction incident_gf(nd_fespace, true);
  incident_gf.Real().SetFromTrueDofs(incident.Real());
  incident_gf.Imag().SetFromTrueDofs(incident.Imag());
  for (const auto &[idx, port] : wp_op)
  {
    if (port.excitation == exc_idx)
    {
      CHECK_THAT(std::abs(port.GetSParameter(incident_gf)), WithinRel(1.0, 1.0e-8));
    }
  }
}

// The driven solvers apply the system operator through the finest level of the
// preconditioner plus the matrix-free wave-port modal correction W (see
// SpaceOperator::GetSystemOperator). It must match the system operator assembled from the
// fixed operators and GetExtraSystemOperator, whose sparse wave-port boundary mass is part
// of the preconditioner.
TEST_CASE("WavePortOperator-SystemOperatorFromPreconditioner",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  // A complex, unshifted preconditioner. This is the default with a sparse direct coarse
  // solver, but not with AMS.
  iodata.solver.linear.pc_mat_real = false;
  iodata.solver.linear.pc_mat_shifted = 0;
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);
  REQUIRE(space_op.GetNDSpaces().GetNumLevels() > 1);

  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);
  const std::complex<double> a0(1.0, 0.0), a1(0.0, omega), a2(-omega * omega, 0.0);
  auto K = space_op.GetStiffnessMatrix<ComplexOperator>(Operator::DIAG_ONE);
  auto C = space_op.GetDampingMatrix<ComplexOperator>(Operator::DIAG_ZERO);
  auto M = space_op.GetMassMatrix<ComplexOperator>(Operator::DIAG_ZERO);
  auto A2 = space_op.GetExtraSystemOperator(omega, Operator::DIAG_ZERO);
  REQUIRE(A2);
  auto A_ref = space_op.GetSystemMatrix(a0, a1, a2, K.get(), C.get(), M.get(), A2.get());
  auto P = space_op.GetPreconditionerMatrix<ComplexOperator>(a0, a1, a2, omega);
  auto A = space_op.GetSystemOperator(omega, *P);
  REQUIRE(A);

  // The modal correction alone, to check that the comparison would see it go missing.
  auto W = space_op.GetWavePortOp().GetModalCorrectionOperator(
      omega, space_op.GetNDSpace(), space_op.GetNDDbcTDofLists().back());
  REQUIRE(W);

  ComplexVector x(A->Width()), y_ref(A->Height()), y(A->Height()), y_W(A->Height());
  x.UseDevice(true);
  y_ref.UseDevice(true);
  y.UseDevice(true);
  y_W.UseDevice(true);
  linalg::SetRandom(comm, x);
  A_ref->Mult(x, y_ref);
  A->Mult(x, y);
  W->Mult(x, y_W);
  y -= y_ref;
  const double diff = linalg::Norml2(comm, y);
  const double norm_ref = linalg::Norml2(comm, y_ref);
  const double norm_W = linalg::Norml2(comm, y_W);
  CAPTURE(diff, norm_ref, norm_W);
  REQUIRE(norm_W > 0.0);
  CHECK(diff <= 1.0e-10 * norm_ref);
  CHECK(diff <= 1.0e-6 * norm_W);
}

// The real-ω (driven) and complex-ω (eigenmode) modal corrections both reconstruct n×H with
// the full complex kₙ of the port mode, matching the i·kₙ·M boundary mass, so for the lossy
// cpw port mode they agree at ω=ω0 up to the cross-section EVP re-solve of the complex-ω
// path. A reconstruction from Re{kₙ} on either path would make them differ by ~0.04a, with
// a≈|Im{kₙ0}|/|Re{kₙ0}| the mode attenuation (the attenuation term largely cancels between
// W_full and W_scalar), so check the difference is well below that.
TEST_CASE("WavePortOperator-ModalCorrectionComplexAttenuation",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);
  auto &nd_fespace = space_op.GetNDSpace();
  const int n = nd_fespace.GetTrueVSize();
  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);

  // Real-ω operator (triggers Initialize(ω0=omega)), then the complex-ω operator reusing
  // the frozen reference; same (empty) essential-dof list so any difference is due to the
  // kₙ convention or the EVP re-solve.
  mfem::Array<int> dbc;
  auto W_real = wp_op.GetModalCorrectionOperator(omega, nd_fespace, dbc);
  auto W_cplx =
      wp_op.EvaluateComplex(std::complex<double>(omega, 0.0), true, nd_fespace, dbc).W;
  REQUIRE(W_real);
  REQUIRE(W_cplx);

  // Largest per-port attenuation ratio a = |Im{kₙ0}|/|Re{kₙ0}| (kn0 frozen by Initialize).
  double atten = 0.0;
  for (const auto &[idx, data] : wp_op)
  {
    if (data.active && std::abs(data.kn0.real()) > 0.0)
    {
      atten = std::max(atten, std::abs(data.kn0.imag()) / std::abs(data.kn0.real()));
    }
  }
  REQUIRE(atten > 0.0);  // cpw mode is lossy, so a Re{kₙ} reconstruction would differ.

  // Apply both to a fixed nonzero vector and compare (each is Σ_k g_k (s_kᵀx) s_k).
  ComplexVector x(n), yr(n), yc(n), diff(n);
  for (auto *v : {&x, &yr, &yc, &diff})
  {
    v->UseDevice(true);
  }
  x = 1.0;
  x.Real().Randomize(1);
  x.Imag().Randomize(2);
  yr = 0.0;
  yc = 0.0;
  W_real->Mult(x, yr);
  W_cplx->Mult(x, yc);
  diff = yc;
  linalg::AXPY(std::complex<double>(-1.0, 0.0), yr, diff);
  double rel_err = linalg::Norml2(comm, diff) / std::max(linalg::Norml2(comm, yr), 1e-300);
  CAPTURE(omega, atten, rel_err);
  CHECK(rel_err < 0.005 * atten);
}

// The wave port S-parameter projection is the unconjugated reaction ∫ (E x H_mode) ⋅ n of
// the field with the port mode, relative to that of the incident wave, which separates the
// incident and reflected modal amplitudes also for a lossy port mode. The unit-overlap mode
// has a real reaction, close to unity. Applied to the 1 W incident wave, sqrt(2) times the
// port's own mode field, the projection must return exactly 1 (a matched port has
// S_ii = 0). The conjugated projection ∫ (E x H_mode⋆) ⋅ n would instead return the complex
// power overlap P of the mode, which has a phase for the lossy cpw port mode, giving a
// spurious S_ii = P - 1 at a matched port.
TEST_CASE("WavePortOperator-LossyModeProjection", "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);
  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);
  wp_op.PrepareFrequency(omega);

  auto &nd_fespace = space_op.GetNDSpace();
  const auto &mesh = *nd_fespace.Get().GetParMesh();
  int bdr_attr_max = mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0;
  for (const auto &[idx, data] : wp_op)
  {
    // The port mode is lossy (complex kₙ), with a real reaction close to unity (the
    // reaction sᵀe = ∫ (n x H) ⋅ E = -∫ (E x H) ⋅ n of the code is negative).
    CAPTURE(idx, data.kn0, data.modal_reaction);
    REQUIRE(std::abs(data.kn0.imag()) > 0.0);
    CHECK(std::abs(data.modal_reaction.imag()) < 1.0e-12);
    CHECK(std::abs(data.modal_reaction + 1.0) < 1.0e-3);

    // Tangential trace of the incident wave on the parent ND space (zero elsewhere). The
    // stored mode has unit overlap, not 1 W: construct the 1 W incident wave explicitly,
    // without using the amplitude helper.
    GridFunction E(nd_fespace, true);
    E = 0.0;
    mfem::Array<int> marker = mesh::AttrToMarker(bdr_attr_max, data.GetAttrList());
    auto er = data.GetModeFieldCoefficientReal(std::numbers::sqrt2);
    auto ei = data.GetModeFieldCoefficientImag(std::numbers::sqrt2);
    E.Real().ProjectBdrCoefficientTangent(*er, marker);
    E.Imag().ProjectBdrCoefficientTangent(*ei, marker);
    const std::complex<double> S = data.GetSParameter(E);
    CAPTURE(S);
    CHECK(std::abs(S - 1.0) < 1.0e-8);
  }
}

// The port field which seeds the basis of the circuit synthesis is the port mode itself, so
// its projection onto the mode is the one of the incident wave (√2 times the mode), 1,
// divided by √2, up to the phase normalization of the field. This holds on conforming
// meshes and on nonconforming ones, without refinement or with a locally refined port.
TEST_CASE("WavePortOperator-SynthesisFieldOnNonconformingMesh",
          "[waveportoperator][Serial][Parallel]")
{
  const auto [nonconforming, refined] =
      GENERATE(table<bool, bool>({{false, false}, {true, false}, {true, true}}));
  CAPTURE(nonconforming, refined);
  const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "coaxial";
  auto config = IoData::ParseAndValidate((dir / "wave_losstan.json").string().c_str());
  config["Model"]["Mesh"] = (dir / config["Model"]["Mesh"].get<std::string>()).string();
  config["Problem"]["Output"] = "";
  config["Solver"]["Order"] = 2;
  if (nonconforming)
  {
    config["Model"]["Refinement"] = {{"MaxIts", 1}};
  }
  if (refined)
  {
    config["Model"]["Refinement"]["Boxes"] = {{{"Levels", 1},
                                               {"BoundingBoxMin", {0.0, -3.0, -1.0}},
                                               {"BoundingBoxMax", {3.0, 3.0, 1.0}}}};
  }
  IoData iodata(config, false);
  auto mesh = LoadScaleParMesh(iodata, Mpi::World());
  REQUIRE(mesh.back()->Get().Nonconforming() == nonconforming);
  SpaceOperator space_op(iodata, mesh);
  auto &nd_fespace = space_op.GetNDSpace();
  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(10.0);
  for (const int port : {1, 2})
  {
    ComplexVector e;
    space_op.GetWavePortFieldVectorPrimaryEt(port, omega, e);
    GridFunction E(nd_fespace, true);
    E.Real().SetFromTrueDofs(e.Real());
    E.Imag().SetFromTrueDofs(e.Imag());
    const double S = std::abs(space_op.GetWavePortOp().GetPort(port).GetSParameter(E));
    CAPTURE(port);
    CHECK_THAT(S * std::numbers::sqrt2, WithinAbs(1.0, 1.0e-8));
  }
}

// The complex-ω wave-port contribution comes from one owned evaluation per port. The full
// operator is the same when built again (from the kept solve, or a new one after the
// tolerance is set again through the public synthesis setter, which invalidates the kept
// solves), the optional evaluation gives the strict operator, and once built an operator
// does not change with later successful evaluations.
TEST_CASE("WavePortOperator-ComplexPortContribution",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadCpwWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);
  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);
  auto &nd_fespace = space_op.GetNDSpace();
  const int n = nd_fespace.GetTrueVSize();
  auto Omega = [&](double f_GHz)
  {
    return 2.0 * std::numbers::pi *
           iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(f_GHz);
  };
  const std::complex<double> omega1(Omega(7.0), Omega(0.05)),
      omega2(Omega(7.5), Omega(0.05));
  // The tolerances of wave-port circuit synthesis (romoperator.cpp).
  constexpr double eig_tol = 1.0e-11, ksp_tol = 1.0e-12;
  wp_op.SetSynthesisEigTol(eig_tol, ksp_tol);

  ComplexVector x(n);
  x.UseDevice(true);
  x.Real().Randomize(1);
  x.Imag().Randomize(2);
  auto Apply = [&](const ComplexOperator &A)
  {
    ComplexVector y(n);
    y.UseDevice(true);
    y = 0.0;
    A.Mult(x, y);
    return y;
  };
  auto RelDiff = [&](const ComplexVector &a, const ComplexVector &b)
  {
    ComplexVector d(a);
    linalg::AXPY(std::complex<double>(-1.0, 0.0), b, d);
    return linalg::Norml2(comm, d) / linalg::Norml2(comm, b);
  };

  auto A1 = space_op.GetExtraSystemOperator(omega1, Operator::DIAG_ZERO);
  REQUIRE(A1);
  const auto y1 = Apply(*A1);
  REQUIRE(linalg::Norml2(comm, y1) > 0.0);
  {
    const auto contribution = wp_op.EvaluateComplex(omega1, true, nd_fespace,
                                                    space_op.GetNDDbcTDofLists().back());
    REQUIRE(contribution.available);
    std::size_t active = 0;
    for (const auto &[idx, data] : wp_op)
    {
      active += data.active;
    }
    CHECK(contribution.kn.size() == active);
  }
  // Built again from the kept solve, and from a new one.
  {
    auto A = space_op.GetExtraSystemOperator(omega1, Operator::DIAG_ZERO);
    REQUIRE(A);
    CHECK(RelDiff(Apply(*A), y1) <= 1.0e-12);
  }
  wp_op.SetSynthesisEigTol(eig_tol, ksp_tol);
  {
    auto A = space_op.GetExtraSystemOperator(omega1, Operator::DIAG_ZERO);
    REQUIRE(A);
    CHECK(RelDiff(Apply(*A), y1) <= 1.0e-8);
  }

  // The optional evaluation at another frequency.
  auto result = space_op.TryGetExtraSystemOperator(omega2, Operator::DIAG_ZERO);
  REQUIRE(result.available);
  REQUIRE(result.A2);
  const auto y2 = Apply(*result.A2);
  {
    auto A = space_op.GetExtraSystemOperator(omega2, Operator::DIAG_ZERO);
    REQUIRE(A);
    CHECK(RelDiff(Apply(*A), y2) <= 1.0e-12);
  }
  {
    auto A = space_op.GetExtraSystemOperator(omega1, Operator::DIAG_ZERO);
    REQUIRE(A);
    CHECK(RelDiff(Apply(*A), y1) <= 1.0e-8);
  }
  CHECK(RelDiff(Apply(*A1), y1) == 0.0);
}

// The wave port mode field E0_<n> of the boundary field output is the 1 W incident wave,
// sqrt(2) times the unit-overlap mode, so it projects to S = 1 as above.
namespace
{

class WavePortModeFieldPostOperator : public PostOperator<ProblemType::DRIVEN>
{
public:
  using PostOperator<ProblemType::DRIVEN>::PostOperator;
  const auto &GetModeField(int idx) const { return port_E0.at(idx); }
};

}  // namespace

TEST_CASE_METHOD(palace::test::SharedTempDir, "WavePortOperator-ModeFieldOutput",
                 "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  auto setup = LoadCpwWaveConfig();
  setup["Problem"]["Output"] = temp_dir.string();
  IoData iodata(setup, /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);
  WavePortModeFieldPostOperator post_op(iodata, space_op);

  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);
  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);
  wp_op.PrepareFrequency(omega);

  auto &nd_fespace = space_op.GetNDSpace();
  const auto &mesh = *nd_fespace.Get().GetParMesh();
  int bdr_attr_max = mesh.bdr_attributes.Size() ? mesh.bdr_attributes.Max() : 0;
  const double scaling = iodata.units.Dimensionalize<Units::ValueType::FIELD_E>(1.0);
  for (const auto &[idx, data] : wp_op)
  {
    GridFunction E(nd_fespace, true);
    E = 0.0;
    mfem::Array<int> marker = mesh::AttrToMarker(bdr_attr_max, data.GetAttrList());
    const auto &E0 = post_op.GetModeField(idx);
    E.Real().ProjectBdrCoefficientTangent(*E0.E0r, marker);
    E.Imag().ProjectBdrCoefficientTangent(*E0.E0i, marker);
    E.Real() *= 1.0 / scaling;
    E.Imag() *= 1.0 / scaling;
    const std::complex<double> S = data.GetSParameter(E);
    CAPTURE(idx, S);
    CHECK(std::abs(S - 1.0) < 1.0e-8);
  }
}

// An inactive wave port is an unloaded boundary, but its unit mass remains part of the
// synthesis coordinate definition when IncludeInSynthesis is true. Verify that exposing
// this unit operator does not accidentally reactivate the physical Robin termination.
TEST_CASE("WavePortOperator-InactiveBoundaryMassForSynthesis",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  auto setup = LoadCpwWaveConfig();
  // Exercise the per-port doubled-real preconditioner override on the restricted port MPI
  // communicator while leaving the full 3D linear solver on its default real factorization.
  // The global real-valued preconditioner approximation must not silently disable the
  // explicit per-port choice.
  setup["Solver"]["Linear"]["ComplexCoarseSolve"] = false;
  setup["Solver"]["Linear"]["PCMatReal"] = true;
  bool first_port = true;
  for (auto &port : setup["Boundaries"]["WavePort"])
  {
    port["ComplexCoarseSolve"] = true;
    port["Active"] = false;
    port["IncludeInSynthesis"] = true;
    port["Excitation"] = first_port ? 1 : 0;
    first_port = false;
  }

  IoData iodata(setup, /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  const auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);
  for (const auto &[idx, data] : wp_op)
  {
    CHECK_FALSE(data.active);
    CHECK(data.include_in_synthesis);
    auto Mp =
        space_op.GetWavePortBoundaryMassMatrix<ComplexOperator>(idx, Operator::DIAG_ZERO);
    REQUIRE(Mp);
  }

  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);
  auto A2 = space_op.GetExtraSystemMatrix<ComplexOperator>(omega, Operator::DIAG_ZERO);
  CHECK_FALSE(A2);
  auto A2_complex = space_op.GetExtraSystemMatrix(std::complex<double>(omega, 1.0e-3),
                                                  Operator::DIAG_ZERO);
  CHECK_FALSE(A2_complex);
}

// The circuit-synthesis modal correction W(ω) = Σ_p g_full,p s_full,p s_full,pᵀ −
// g_scalar,p s_scalar,p s_scalar,pᵀ is folded into a fixed reduced pencil by tracking the
// port modal vectors s(ω) across the band. A homogeneous cross-section has a separable mode
// whose transverse shape is fixed (only k_n(ω) scales), so the sampled s(ω) span a rank-1
// subspace and a center-frozen shape is exact. A transversely inhomogeneous guide (slab)
// supports hybrid modes whose shape rotates with ω, so the samples span rank>=2 and a
// center-frozen single vector is inadequate. Verify both on the slab-loaded iris guide:
// (a) the s_full samples are genuinely rank>=2, (b) projecting onto the band-center shape
// leaves a large residual.
TEST_CASE("WavePortOperator-ModalCorrectionRotationSubspace",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  IoData iodata(LoadIrisWaveConfig(), /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);

  auto nd = [&](double f)
  { return iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(f); };
  // Sample from just above the mode cutoff (~6.3 GHz), where the hybrid shape redistributes
  // fastest between slab and air, up through well-separated, to expose the rotation.
  const double f_lo = 6.5, f_hi = 13.0;
  const double w_ref = 2.0 * std::numbers::pi * nd(0.5 * (f_lo + f_hi));

  auto ports = space_op.GetModalCorrectionSynthesisPorts(w_ref);
  REQUIRE(!ports.empty());

  const int msamp = 9;
  bool checked_any = false;
  for (int port_idx : ports)
  {
    // Sample the full modal vector across the band (the band-center sample is the "frozen"
    // reference shape, picked as i_ref below).
    std::vector<std::unique_ptr<ComplexVector>> sf;
    std::vector<double> nf;
    for (int i = 0; i < msamp; i++)
    {
      const double fi = f_lo + (f_hi - f_lo) * i / (msamp - 1);
      auto smp = space_op.SampleModalCorrectionVectors(
          port_idx, std::complex<double>(2.0 * std::numbers::pi * nd(fi), 0.0));
      if (!smp.active)
      {
        continue;
      }
      nf.push_back(linalg::Norml2(comm, *smp.s_full));
      sf.push_back(std::move(smp.s_full));
    }
    const int m = static_cast<int>(sf.size());
    if (m < 2)
    {
      continue;  // inactive/cutoff port modes carry no correction to track
    }
    checked_any = true;

    // (a) Rank of the sampled subspace: the Hermitian Gram of the unit-normalized samples
    // has eigenvalues equal to the squared singular values of the stacked matrix. A
    // rotating mode has a non-negligible second singular value; a separable one is rank-1
    // (σ₂/σ₁ ~ 0).
    Eigen::MatrixXcd G(m, m);
    for (int i = 0; i < m; i++)
    {
      for (int j = 0; j < m; j++)
      {
        G(i, j) = linalg::Dot(comm, *sf[i], *sf[j]) / (nf[i] * nf[j]);
      }
    }
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> es(G);
    const auto sv = es.eigenvalues();  // ascending
    const double sigma1 = std::sqrt(std::max(0.0, sv(m - 1)));
    const double sigma2 = std::sqrt(std::max(0.0, sv(m - 2)));
    const double rank_ratio = sigma2 / std::max(sigma1, 1e-300);
    INFO("s_full sampled subspace σ₂/σ₁ = " << rank_ratio);
    CHECK(rank_ratio > 1.0e-3);  // decisively above the rank-1 numerical floor (~1e-13)

    // (b) Center-freeze error: project each sample onto the 1-D span of the band-center
    // shape and measure the relative residual. A frozen (rank-1) model would represent the
    // whole band by this single direction, so a large residual quantifies the rotation it
    // misses.
    const int i_ref = m / 2;
    const std::complex<double> ref_sq =
        linalg::Dot(comm, *sf[i_ref], *sf[i_ref]);  // ‖s_ref‖²
    double max_resid = 0.0;
    for (int i = 0; i < m; i++)
    {
      // Least-squares coefficient c = <s_ref, s_i> / ‖s_ref‖². linalg::Dot(a,b) = <b,a>
      // (conjugate on the first arg), so <s_ref, s_i> = Dot(s_i, s_ref).
      const std::complex<double> proj = linalg::Dot(comm, *sf[i], *sf[i_ref]) / ref_sq;
      ComplexVector d(*sf[i]);
      d.AXPY(-proj, *sf[i_ref]);  // s_i − proj·s_ref
      max_resid = std::max(max_resid, linalg::Norml2(comm, d) / nf[i]);
    }
    INFO("center-freeze max relative residual over band = " << max_resid);
    CHECK(max_resid > 0.1);  // freezing the shape at band center is inadequate
  }
  REQUIRE(checked_any);  // the slab hybrid port mode must be active and tracked
}

// Wave ports on a parallel plate guide along z (width w, gap h in um) with a London slab of
// thickness d above the gap, compared to the exact TM0 mode index from the dispersion
// relation p tanh(p h) = -(q/eps) coth(q d) with a free back face (tanh(q d) for a PEC back
// face), where p^2 = k0^2 (n^2 - 1), q^2 = 1/lambda^2 + p^2, and eps = 1 - 1/(k0 lambda)^2.
// The wide gap keeps n_eff below the default spectral shift of the port mode solve. The
// thin gap makes the mode slower than bulk waves (n_eff = 1.29 and 1.18), above the default
// shift, so it must be found with and without a Target.
TEST_CASE("WavePortOperator London slab", "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  constexpr double lambda = 0.1, w = 1.0, d = 0.1, l = 2.0, freq_ghz = 500.0;
  for (int c = 0; c < 6; c++)
  {
    // Wide gap and thin gap without a Target, and thin gap with one, with a free or PEC
    // back face.
    const double h = (c < 2) ? 5.0 : 0.2, target = (c < 4) ? 0.0 : 1.25;
    const bool pec_back = (c % 2 == 1);
    json ports = json::array({{{"Index", 1}, {"Attributes", {4}}, {"Excitation", true}},
                              {{"Index", 2}, {"Attributes", {5}}}});
    if (target > 0.0)
    {
      for (auto &port : ports)
      {
        port["Target"] = target;
      }
    }
    json setup = {
        {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
        {"Model", {{"Mesh", "london_slab.mesh"}, {"L0", 1.0e-6}}},
        {"Domains",
         {{"Materials", json::array({{{"Attributes", {1}}},
                                     {{"Attributes", {2}}, {"LondonDepth", lambda}}})}}},
        {"Boundaries",
         {{"PEC", {{"Attributes", pec_back ? json({1, 2}) : json({1})}}},
          {"WavePort", ports}}},
        {"Solver",
         {{"Order", 2},
          {"Driven",
           {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
    IoData iodata(setup, /*print=*/false);

    // Hexahedra: attribute 1 for the gap and 2 for the slab; boundary attributes 1 (y = 0),
    // 2 (y = h + d), 3 (x = 0, w), 4 (z = 0), and 5 (z = l).
    constexpr int nx = 2, ny_gap = 8, ny_slab = 8, nz = 2, ny = ny_gap + ny_slab;
    auto smesh = std::make_unique<mfem::Mesh>(
        3, (nx + 1) * (ny + 1) * (nz + 1), nx * ny * nz, 2 * (nx * nz + ny * nz + nx * ny));
    for (int k = 0; k <= nz; k++)
    {
      for (int j = 0; j <= ny; j++)
      {
        const double y = (j <= ny_gap) ? h * j / ny_gap : h + d * (j - ny_gap) / ny_slab;
        for (int i = 0; i <= nx; i++)
        {
          smesh->AddVertex(w * i / nx, y, l * k / nz);
        }
      }
    }
    auto v = [&](int i, int j, int k) { return i + (nx + 1) * (j + (ny + 1) * k); };
    for (int k = 0; k < nz; k++)
    {
      for (int j = 0; j < ny; j++)
      {
        for (int i = 0; i < nx; i++)
        {
          smesh->AddHex(v(i, j, k), v(i + 1, j, k), v(i + 1, j + 1, k), v(i, j + 1, k),
                        v(i, j, k + 1), v(i + 1, j, k + 1), v(i + 1, j + 1, k + 1),
                        v(i, j + 1, k + 1), (j < ny_gap) ? 1 : 2);
        }
      }
    }
    for (int k = 0; k < nz; k++)
    {
      for (int i = 0; i < nx; i++)
      {
        smesh->AddBdrQuad(v(i, 0, k), v(i, 0, k + 1), v(i + 1, 0, k + 1), v(i + 1, 0, k),
                          1);
        smesh->AddBdrQuad(v(i, ny, k), v(i + 1, ny, k), v(i + 1, ny, k + 1),
                          v(i, ny, k + 1), 2);
      }
      for (int j = 0; j < ny; j++)
      {
        smesh->AddBdrQuad(v(0, j, k), v(0, j + 1, k), v(0, j + 1, k + 1), v(0, j, k + 1),
                          3);
        smesh->AddBdrQuad(v(nx, j, k), v(nx, j, k + 1), v(nx, j + 1, k + 1),
                          v(nx, j + 1, k), 3);
      }
    }
    for (int j = 0; j < ny; j++)
    {
      for (int i = 0; i < nx; i++)
      {
        smesh->AddBdrQuad(v(i, j, 0), v(i, j + 1, 0), v(i + 1, j + 1, 0), v(i + 1, j, 0),
                          4);
        smesh->AddBdrQuad(v(i, j, nz), v(i + 1, j, nz), v(i + 1, j + 1, nz),
                          v(i, j + 1, nz), 5);
      }
    }
    smesh->FinalizeHexMesh(1, 1, true);
    iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
    iodata.NondimensionalizeInputs(smesh);
    std::vector<std::unique_ptr<Mesh>> mesh_vec;
    mesh_vec.push_back(
        std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
    SpaceOperator space_op(iodata, mesh_vec);

    auto &wp_op = space_op.GetWavePortOp();
    REQUIRE(wp_op.Size() == 2);
    const double omega =
        2.0 * std::numbers::pi *
        iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
    wp_op.PrepareFrequency(omega);
    const double k0 =
        2.0 * std::numbers::pi * freq_ghz * 1.0e9 / electromagnetics::c0_ * 1.0e-6;
    const double eps = 1.0 - 1.0 / (k0 * k0 * lambda * lambda);
    auto F = [&](double n)
    {
      const double p = k0 * std::sqrt(n * n - 1.0);
      const double q = std::sqrt(1.0 / (lambda * lambda) + p * p);
      const double g = pec_back ? std::tanh(q * d) : 1.0 / std::tanh(q * d);
      return p * std::tanh(p * h) + q * g / eps;
    };
    double lo = 1.0 + 1.0e-12, hi = 10.0;
    for (int it = 0; it < 200; it++)
    {
      const double mid = 0.5 * (lo + hi);
      ((F(mid) < 0.0) ? lo : hi) = mid;
    }
    const double n_exact = 0.5 * (lo + hi);
    for (const auto &[idx, data] : wp_op)
    {
      const double n_eff = data.kn0.real() / omega;
      CAPTURE(h, target, pec_back, idx, n_exact, n_eff, data.kn0.imag() / omega);
      CHECK(std::abs(data.kn0.imag()) < 1.0e-6 * std::abs(data.kn0.real()));
      CHECK_THAT(n_eff, WithinRel(n_exact, 1.0e-7));
    }
  }
}

TEST_CASE("WavePortOperator absorbing boundaries on the port edges",
          "[waveportoperator][Serial][Parallel]")
{
  // The ports z = 0 and z = L of a box between PEC plates at y = 0 and y = H, with
  // absorbing sides at x = 0 and x = W, have the cross-section of
  // test::ExactAbsorbingParallelPlateKn, whose fundamental mode (m = 0) is the port mode,
  // with the absorbing boundary condition of the 3D solve, of first or second order, on
  // the edges of the ports. The two conditions give modes 1e-2 apart. With the
  // second-order condition, the m = 1 mode with Eₓ = 0, whose field along the guide, Eₙ,
  // varies along the absorbing edges, has the terms which couple Eₙ and Eₜ on them: next
  // to the m = 1 mode with Hₓ = 0, it is the second mode from the target n_eff = 0.76, and
  // the other modes are far from both. (The regression case
  // rectangular_guide_driven_absorbing_edges checks the port boundary condition with the
  // term of the second-order condition along these edges.)
  MPI_Comm comm = Mpi::World();
  constexpr double W = 1.0, H = 0.5, L = 0.5, freq_ghz = 0.5;
  const auto order_and_m = GENERATE(std::pair{1, 0}, std::pair{2, 0}, std::pair{2, 1});
  const int abc_order = order_and_m.first, m = order_and_m.second;
  auto Port = [m](int attr, bool excitation)
  {
    json port = {{"Index", attr == 1 ? 1 : 2}, {"Attributes", {attr}}};
    if (excitation)
    {
      port["Excitation"] = true;
    }
    if (m > 0)
    {
      port["Mode"] = 2;
      port["Target"] = 0.76;
    }
    return port;
  };
  // MakeCartesian3D boundary attributes: z = 0 is 1, y = 0 is 2, x = W is 3, y = H is 4,
  // x = 0 is 5, and z = L is 6.
  json setup = {
      {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
      {"Model", {{"Mesh", "box.mesh"}, {"L0", 1.0}}},
      {"Domains", {{"Materials", json::array({{{"Attributes", {1}}}})}}},
      {"Boundaries",
       {{"PEC", {{"Attributes", {2, 4}}}},
        {"Absorbing", {{"Attributes", {3, 5}}, {"Order", abc_order}}},
        {"WavePort", json::array({Port(1, true), Port(6, false)})}}},
      {"Solver",
       {{"Order", 2},
        {"Driven",
         {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
  IoData iodata(setup, /*print=*/false);
  auto smesh = std::make_unique<mfem::Mesh>(
      mfem::Mesh::MakeCartesian3D(8, 4, 1, mfem::Element::HEXAHEDRON, W, H, L));
  iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
  iodata.NondimensionalizeInputs(smesh);
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
  auto space_op = std::make_unique<SpaceOperator>(iodata, mesh);
  auto &wp_op = space_op->GetWavePortOp();
  REQUIRE(wp_op.Size() == 2);
  const double omega =
      2.0 * std::numbers::pi *
      iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
  wp_op.PrepareFrequency(omega);
  const double k0 = 2.0 * std::numbers::pi * freq_ghz * 1.0e9 / electromagnetics::c0_;
  const auto n_exact = test::ExactAbsorbingParallelPlateKn(W, H, k0, m, abc_order) / k0;
  const auto n_other = test::ExactAbsorbingParallelPlateKn(W, H, k0, m, 3 - abc_order) / k0;
  CHECK(std::abs(n_other - n_exact) > 1.0e-2 * std::abs(n_exact));
  for (const auto &[idx, data] : wp_op)
  {
    const std::complex<double> n_eff = data.kn0 / omega;
    CAPTURE(abc_order, m, idx, n_eff, n_exact, n_other);
    CHECK(std::abs(n_eff - n_exact) < (m == 0 ? 1.0e-5 : 1.0e-3) * std::abs(n_exact));
  }
}

TEST_CASE("WavePortOperator WavePortPEC on second-order absorbing edges",
          "[waveportoperator][Serial][Parallel]")
{
  // The box of "WavePortOperator absorbing boundaries on the port edges", with second-order
  // absorbing sides which are also "WavePortPEC": PEC for the port mode solves, so the
  // ports have the TE10 mode of a PEC rectangle, with kₙ² = k₀² - (π/W)², and the
  // absorbing sides have no second-order terms on their edges, nor the port boundary
  // condition along them.
  MPI_Comm comm = Mpi::World();
  constexpr double W = 1.0, H = 0.5, L = 0.5, freq_ghz = 0.5;
  const bool waveport_pec = GENERATE(false, true);
  json setup = {
      {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
      {"Model", {{"Mesh", "box.mesh"}, {"L0", 1.0}}},
      {"Domains", {{"Materials", json::array({{{"Attributes", {1}}}})}}},
      {"Boundaries",
       {{"PEC", {{"Attributes", {2, 4}}}},
        {"Absorbing", {{"Attributes", {3, 5}}, {"Order", 2}}},
        {"WavePort", json::array({{{"Index", 1}, {"Attributes", {1}}, {"Excitation", true}},
                                  {{"Index", 2}, {"Attributes", {6}}}})}}},
      {"Solver",
       {{"Order", 2},
        {"Driven",
         {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
  if (waveport_pec)
  {
    setup["Boundaries"]["WavePortPEC"] = {{"Attributes", {3, 5}}};
  }
  IoData iodata(setup, /*print=*/false);
  auto smesh = std::make_unique<mfem::Mesh>(
      mfem::Mesh::MakeCartesian3D(8, 4, 1, mfem::Element::HEXAHEDRON, W, H, L));
  iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
  iodata.NondimensionalizeInputs(smesh);
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
  SpaceOperator space_op(iodata, mesh);
  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() == 2);
  const double omega =
      2.0 * std::numbers::pi *
      iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
  wp_op.PrepareFrequency(omega);
  const double k0 = 2.0 * std::numbers::pi * freq_ghz * 1.0e9 / electromagnetics::c0_;
  const double n_pec = std::sqrt(1.0 - std::pow(std::numbers::pi / (W * k0), 2));
  for (const auto &[idx, data] : wp_op)
  {
    const std::complex<double> n_eff = data.kn0 / omega;
    CAPTURE(waveport_pec, idx, n_eff, n_pec);
    CHECK(data.second_order_farfield_edges == !waveport_pec);
    if (waveport_pec)
    {
      CHECK(data.farfield_edges.empty());
      CHECK(std::abs(n_eff - n_pec) < 1.0e-4 * n_pec);
    }
    else
    {
      CHECK(std::abs(n_eff - n_pec) > 1.0e-2 * n_pec);
    }
  }
}

TEST_CASE("WavePortOperator edge term of second-order absorbing boundaries",
          "[waveportoperator][Serial][Parallel]")
{
  // The ports of the box of "WavePortOperator absorbing boundaries on the port edges", with
  // second-order absorbing sides, have the term of the second-order condition along their
  // edges on them in the full n×H form of the mode (here 0.18 of its face term), and so in
  // the modal correction W: the complex-frequency path of eigenmode simulations and circuit
  // synthesis (EvaluateComplex), at a real frequency, gives the W of driven simulations
  // (GetModalCorrectionOperator).
  MPI_Comm comm = Mpi::World();
  constexpr double W = 1.0, H = 0.5, L = 0.5, freq_ghz = 0.5;
  json setup = {
      {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
      {"Model", {{"Mesh", "box.mesh"}, {"L0", 1.0}}},
      {"Domains", {{"Materials", json::array({{{"Attributes", {1}}}})}}},
      {"Boundaries",
       {{"PEC", {{"Attributes", {2, 4}}}},
        {"Absorbing", {{"Attributes", {3, 5}}, {"Order", 2}}},
        {"WavePort", json::array({{{"Index", 1}, {"Attributes", {1}}, {"Excitation", true}},
                                  {{"Index", 2}, {"Attributes", {6}}}})}}},
      {"Solver",
       {{"Order", 2},
        {"Driven",
         {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
  IoData iodata(setup, /*print=*/false);
  auto smesh = std::make_unique<mfem::Mesh>(
      mfem::Mesh::MakeCartesian3D(8, 4, 1, mfem::Element::HEXAHEDRON, W, H, L));
  iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
  iodata.NondimensionalizeInputs(smesh);
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
  SpaceOperator space_op(iodata, mesh);
  auto &wp_op = space_op.GetWavePortOp();
  auto &nd_fespace = space_op.GetNDSpace();
  const auto &dbc_tdof_list = space_op.GetNDDbcTDofLists().back();
  const double omega =
      2.0 * std::numbers::pi *
      iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
  wp_op.SetSynthesisEigTol(1.0e-11, 1.0e-12);

  const int n = nd_fespace.GetTrueVSize();
  ComplexVector x(n), y_real(n), y_complex(n);
  x.UseDevice(true);
  for (auto *y : {&y_real, &y_complex})
  {
    y->UseDevice(true);
    *y = 0.0;
  }
  x.Real().Randomize(1);
  x.Imag().Randomize(2);
  linalg::SetSubVector(x, dbc_tdof_list, 0.0);

  auto W_real = wp_op.GetModalCorrectionOperator(omega, nd_fespace, dbc_tdof_list);
  REQUIRE(W_real);
  W_real->Mult(x, y_real);
  const auto contribution = wp_op.EvaluateComplex(omega, true, nd_fespace, dbc_tdof_list);
  REQUIRE(contribution.available);
  REQUIRE(contribution.W);
  contribution.W->Mult(x, y_complex);

  // The edge term and the face term of the full n×H form of the mode of each port.
  for (const auto &[idx, data] : wp_op)
  {
    auto cr = data.GetModeExcitationCoefficientReal(true);
    auto ci = data.GetModeExcitationCoefficientImag(true);
    REQUIRE(data.GetModeEdgeIntegrator(false, 1.0));
    double norm[2] = {0.0, 0.0};
    mfem::Array<int> marker(data.GetAttrMarker());
    for (int k = 0; k < 2; k++)
    {
      mfem::LinearForm lr(&nd_fespace.Get()), li(&nd_fespace.Get());
      if (k == 0)
      {
        lr.AddBoundaryIntegrator(new VectorFEBoundaryLFIntegrator(*cr), marker);
        li.AddBoundaryIntegrator(new VectorFEBoundaryLFIntegrator(*ci), marker);
      }
      else
      {
        lr.AddBoundaryIntegrator(data.GetModeEdgeIntegrator(false, 1.0).release(), marker);
        li.AddBoundaryIntegrator(data.GetModeEdgeIntegrator(true, 1.0).release(), marker);
      }
      ComplexVector v(n);
      v.UseDevice(true);
      for (auto [lf, t] : {std::pair{&lr, &v.Real()}, std::pair{&li, &v.Imag()}})
      {
        lf->UseFastAssembly(false);
        lf->Assemble();
        nd_fespace.GetProlongationMatrix()->MultTranspose(*lf, *t);
      }
      norm[k] = linalg::Norml2(comm, v);
    }
    CAPTURE(idx, norm[0], norm[1]);
    CHECK(norm[1] > 0.1 * norm[0]);
    CHECK(norm[1] < 0.3 * norm[0]);
  }

  auto RelDiff = [&](const ComplexVector &a, const ComplexVector &b)
  {
    ComplexVector d(a);
    linalg::AXPY(std::complex<double>(-1.0, 0.0), b, d);
    return linalg::Norml2(comm, d) / linalg::Norml2(comm, b);
  };
  CAPTURE(RelDiff(y_complex, y_real));
  CHECK(RelDiff(y_complex, y_real) < 1.0e-6);
}

TEST_CASE("WavePortOperator mode which gains energy on second-order absorbing edges",
          "[waveportoperator][Serial][Parallel]")
{
  // The ports z = 0 and z = L of a box with the cross-section of "ModeEigenSolver slow
  // modes on second-order absorbing edges", a slab of permittivity 11.45 and thickness d on
  // a PMC plane y = 0 under the absorbing boundary y = H, between PEC sides: with the
  // second-order absorbing boundary condition, the port mode, the TE0 mode of the slab,
  // gains energy along the port, and each port warns about it.
  MPI_Comm comm = Mpi::World();
  constexpr double W = 1.0e-3, H = 5.0e-3, L = 2.0e-3, d = 3.0e-3, freq_ghz = 7.0;
  const int abc_order = GENERATE(1, 2);
  // MakeCartesian3D boundary attributes: z = 0 is 1, y = 0 is 2, x = W is 3, y = H is 4,
  // x = 0 is 5, and z = L is 6.
  json setup = {
      {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
      {"Model", {{"Mesh", "box.mesh"}, {"L0", 1.0}}},
      {"Domains",
       {{"Materials", json::array({{{"Attributes", {1}}, {"Permittivity", 11.45}},
                                   {{"Attributes", {2}}}})}}},
      {"Boundaries",
       {{"PEC", {{"Attributes", {3, 5}}}},
        {"Absorbing", {{"Attributes", {4}}, {"Order", abc_order}}},
        {"WavePort", json::array({{{"Index", 1}, {"Attributes", {1}}, {"Excitation", true}},
                                  {{"Index", 2}, {"Attributes", {6}}}})}}},
      {"Solver",
       {{"Order", 2},
        {"Driven",
         {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
  IoData iodata(setup, /*print=*/false);
  auto smesh = std::make_unique<mfem::Mesh>(
      mfem::Mesh::MakeCartesian3D(1, 10, 2, mfem::Element::HEXAHEDRON, W, H, L));
  mfem::Vector center(3);
  for (int e = 0; e < smesh->GetNE(); e++)
  {
    smesh->GetElementCenter(e, center);
    smesh->SetAttribute(e, (center(1) < d) ? 1 : 2);
  }
  smesh->SetAttributes();
  iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
  iodata.NondimensionalizeInputs(smesh);
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
  SpaceOperator space_op(iodata, mesh);
  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() == 2);
  const double omega =
      2.0 * std::numbers::pi *
      iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
  const auto out = test::CaptureStdout([&] { wp_op.PrepareFrequency(omega); });
  for (const auto &[idx, data] : wp_op)
  {
    const std::complex<double> n_eff = data.kn0 / omega;
    CAPTURE(abc_order, idx, n_eff);
    CHECK(n_eff.real() > std::sqrt(2.0));
    CHECK((n_eff.imag() > 0.0) == (abc_order > 1));
  }
  if (Mpi::Root(comm))
  {
    CAPTURE(abc_order);
    CHECK((out.find("with field on second-order absorbing edges which are not passive") !=
           std::string::npos) == (abc_order > 1));
  }
}

TEST_CASE("WavePortOperator warns once when roundoff limits the accuracy of its mode",
          "[waveportoperator][Serial][Parallel]")
{
  // The ports z = 0 and z = 1 of a parallel-plate guide 1 wide, 0.4 high and 1 long in
  // units of L0, with PEC plates y = 0 and y = 0.4 and PMC sides, of TEM mode n_eff = 1: a
  // guide 1 cm wide, or a guide 10 nm wide with elements of a few nanometers, where
  // roundoff limits the accuracy of the mode at 10 and 20 GHz. Each port then warns once.
  MPI_Comm comm = Mpi::World();
  const double L0 = GENERATE(1.0e-2, 1.0e-8);
  // MakeCartesian3D boundary attributes: z = 0 is 1, y = 0 is 2, x = 1 is 3, y = 0.4 is 4,
  // x = 0 is 5, and z = 1 is 6.
  json setup = {
      {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
      {"Model", {{"Mesh", "box.mesh"}, {"L0", L0}}},
      {"Domains", {{"Materials", json::array({{{"Attributes", {1}}}})}}},
      {"Boundaries",
       {{"PEC", {{"Attributes", {2, 4}}}},
        {"WavePort", json::array({{{"Index", 1}, {"Attributes", {1}}, {"Excitation", true}},
                                  {{"Index", 2}, {"Attributes", {6}}}})}}},
      {"Solver",
       {{"Order", 1},
        {"Driven", {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {10.0}}}})}}}}}};
  IoData iodata(setup, /*print=*/false);
  auto smesh = std::make_unique<mfem::Mesh>(
      mfem::Mesh::MakeCartesian3D(2, 2, 2, mfem::Element::HEXAHEDRON, 1.0, 0.4, 1.0));
  iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
  iodata.NondimensionalizeInputs(smesh);
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
  SpaceOperator space_op(iodata, mesh);
  auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() == 2);
  std::string out;
  for (const double freq_ghz : {10.0, 20.0})
  {
    const double omega =
        2.0 * std::numbers::pi *
        iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
    out += test::CaptureStdout([&] { wp_op.PrepareFrequency(omega); });
    for (const auto &[idx, data] : wp_op)
    {
      const std::complex<double> n_eff = data.kn0 / omega;
      CAPTURE(L0, freq_ghz, idx, n_eff);
      CHECK(std::abs(n_eff - 1.0) < ((L0 < 1.0e-6) ? 1.0e-3 : 1.0e-9));
    }
  }
  if (Mpi::Root(comm))
  {
    CAPTURE(L0);
    for (const int attr : {1, 6})
    {
      const auto warning = fmt::format("Roundoff limits the accuracy of the propagation "
                                       "constant of the mode of the wave port with "
                                       "attributes {} (",
                                       attr);
      int count = 0;
      for (auto pos = out.find(warning); pos != std::string::npos;
           pos = out.find(warning, pos + 1))
      {
        count++;
      }
      CAPTURE(attr);
      CHECK(count == ((L0 < 1.0e-6) ? 1 : 0));
    }
  }
}

TEST_CASE("WavePortOperator anisotropic permeability",
          "[waveportoperator][Serial][Parallel]")
{
  // The port z = 0 of a PEC box W x H x L with μ = diag(μx, μy, μz) has the modes of
  // "ModeEigenSolver anisotropic permeability": the mode with E along y, varying along x,
  // has kₙ² = μx (k₀² - (π/W)²/μz), that with E along x, varying along y, kₙ² = μy (k₀² -
  // (π/H)²/μz), and with the uniaxial μ = diag(μₜ, μₜ, μz), the TM11 mode has kₙ² = μₜ k₀²
  // - (π/W)² - (π/H)², independent of μz. For μ with the principal values (2, 1.5, 1)
  // rotated by 30 degrees about y, tilted from the port normal, the mode with E along y has
  // kₙ² = μxx (k₀² - (μ⁻¹)zz (π/W)²). The in-plane magnetic field of the mode, of its n×H
  // and of the port boundary condition, has the inverse permeability rotated by 90 degrees
  // as well: for the first mode, with the voltage V = E₀ H across the guide at x = W/2,
  // Z_PV = 2 (H/W) Z₀ k₀ μx / kₙ.
  MPI_Comm comm = Mpi::World();
  constexpr double W = 1.0, H = 0.4, L = 0.25, freq_ghz = 0.5;
  const double k0 = 2.0 * std::numbers::pi * freq_ghz * 1.0e9 / electromagnetics::c0_;
  const double c = std::cos(std::numbers::pi / 6.0), s = std::sin(std::numbers::pi / 6.0);
  struct Mode
  {
    std::array<double, 3> mu;
    std::array<std::array<double, 3>, 3> axes;
    double kn2;
    bool te10;
  };
  const std::array<std::array<double, 3>, 3> identity = {
      {{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
  const double mu_xx = 2.0 * c * c + s * s, muinv_zz = 0.5 * s * s + c * c;
  const Mode modes[] = {{{2.0, 3.0, 1.0},
                         identity,
                         2.0 * (k0 * k0 - std::pow(std::numbers::pi / W, 2)),
                         true},
                        {{2.0, 3.0, 1.0},
                         identity,
                         3.0 * (k0 * k0 - std::pow(std::numbers::pi / H, 2)),
                         false},
                        {{1.5, 1.5, 1.0},
                         identity,
                         1.5 * k0 * k0 - std::pow(std::numbers::pi / W, 2) -
                             std::pow(std::numbers::pi / H, 2),
                         false},
                        {{2.0, 1.5, 1.0},
                         {{{c, 0.0, -s}, {0.0, 1.0, 0.0}, {s, 0.0, c}}},
                         mu_xx * (k0 * k0 - muinv_zz * std::pow(std::numbers::pi / W, 2)),
                         false}};
  for (const auto &mode : modes)
  {
    const double kn_exact = std::sqrt(mode.kn2);
    // MakeCartesian3D boundary attributes: z = 0 is 1, and the other faces 2 to 6.
    json port = {{"Index", 1},          {"Attributes", {1}},
                 {"Excitation", true},  {"Target", kn_exact / k0},
                 {"EigenTol", 1.0e-10}, {"KSPTol", 1.0e-10}};
    if (mode.te10)
    {
      port["VoltagePath"] = json::array({{0.5 * W, 0.0, 0.0}, {0.5 * W, H, 0.0}});
    }
    json setup = {
        {"Problem", {{"Type", "Driven"}, {"Output", ""}}},
        {"Model", {{"Mesh", "box.mesh"}, {"L0", 1.0}}},
        {"Domains",
         {{"Materials", json::array({{{"Attributes", {1}},
                                      {"Permeability", mode.mu},
                                      {"MaterialAxes", mode.axes}}})}}},
        {"Boundaries",
         {{"PEC", {{"Attributes", {2, 3, 4, 5, 6}}}}, {"WavePort", json::array({port})}}},
        {"Solver",
         {{"Order", 2},
          {"Driven",
           {{"Samples", json::array({{{"Type", "Point"}, {"Freq", {freq_ghz}}}})}}}}}};
    IoData iodata(setup, /*print=*/false);
    auto smesh = std::make_unique<mfem::Mesh>(
        mfem::Mesh::MakeCartesian3D(30, 12, 1, mfem::Element::HEXAHEDRON, W, H, L));
    iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
    iodata.NondimensionalizeInputs(smesh);
    std::vector<std::unique_ptr<Mesh>> mesh;
    mesh.push_back(std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(comm, *smesh)));
    SpaceOperator space_op(iodata, mesh);

    auto &wp_op = space_op.GetWavePortOp();
    REQUIRE(wp_op.Size() == 1);
    const double omega =
        2.0 * std::numbers::pi *
        iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq_ghz);
    wp_op.PrepareFrequency(omega);
    for (const auto &[idx, data] : wp_op)
    {
      const std::complex<double> n_eff = data.kn0 / omega;
      CAPTURE(mode.mu, n_eff, kn_exact / k0);
      CHECK(std::abs(n_eff - kn_exact / k0) < 1.0e-5 * kn_exact / k0);
      if (mode.te10)
      {
        const double Z_PV =
            data.GetCharacteristicImpedance().real() * electromagnetics::Z0_;
        const double Z_PV_exact =
            2.0 * (H / W) * electromagnetics::Z0_ * k0 * mode.mu[0] / kn_exact;
        CAPTURE(Z_PV, Z_PV_exact);
        CHECK_THAT(Z_PV, WithinRel(Z_PV_exact, 1.0e-4));
      }
    }
  }
}

// The traces of cpw_wave_uniform are interior PEC sheets crossing the wave ports when the
// mesh is not cracked. Refining the elements next to the ports on one side of the trace
// plane makes the port submeshes nonconforming, with master edges on the unrefined side of
// the trace lines which have no boundary elements: the port DoFs on the PEC segments must
// be essential (masters included), and no others.
TEST_CASE("WavePortOperator-InteriorPECOnNonconformingPorts",
          "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  json setup = LoadCpwWaveConfig();
  setup["Model"]["CrackInternalBoundaryElements"] = false;
  IoData iodata(setup, /*print=*/false);

  std::vector<std::unique_ptr<Mesh>> mesh_io;
  {
    auto smesh = mesh::Load(iodata, comm);
    if (smesh)
    {
      // Plane of the interior PEC boundary elements (coordinate axis and value).
      const auto &pec = iodata.boundaries.pec.attributes;
      mfem::Vector lo(3), hi(3);
      lo = mfem::infinity();
      hi = -mfem::infinity();
      for (int be = 0; be < smesh->GetNBE(); be++)
      {
        int e1, e2;
        smesh->GetFaceElements(smesh->GetBdrElementFaceIndex(be), &e1, &e2);
        if (e2 < 0 ||
            std::find(pec.begin(), pec.end(), smesh->GetBdrAttribute(be)) == pec.end())
        {
          continue;
        }
        mfem::Array<int> v;
        smesh->GetBdrElementVertices(be, v);
        for (int i : v)
        {
          for (int d = 0; d < 3; d++)
          {
            lo(d) = std::min(lo(d), smesh->GetVertex(i)[d]);
            hi(d) = std::max(hi(d), smesh->GetVertex(i)[d]);
          }
        }
      }
      int axis = -1;
      for (int d = 0; d < 3; d++)
      {
        if (hi(d) - lo(d) < 1.0e-9 * (1.0 + std::abs(lo(d))))
        {
          axis = d;
        }
      }
      REQUIRE(axis >= 0);

      // Refine the elements next to the wave ports on one side of the trace plane.
      std::vector<int> port_attrs;
      for (const auto &[idx, data] : iodata.boundaries.waveport)
      {
        port_attrs.insert(port_attrs.end(), data.attributes.begin(), data.attributes.end());
      }
      smesh->EnsureNCMesh(true);
      mfem::Array<int> marked;
      mfem::Vector c(3);
      for (int be = 0; be < smesh->GetNBE(); be++)
      {
        if (std::find(port_attrs.begin(), port_attrs.end(), smesh->GetBdrAttribute(be)) ==
            port_attrs.end())
        {
          continue;
        }
        int e1, e2;
        smesh->GetFaceElements(smesh->GetBdrElementFaceIndex(be), &e1, &e2);
        smesh->GetElementCenter(e1, c);
        if (c(axis) > lo(axis))
        {
          marked.Append(e1);
        }
      }
      marked.Sort();
      marked.Unique();
      smesh->GeneralRefinement(marked, 1, 0);
    }
    if (iodata.model.Lc <= 0.0)
    {
      iodata.model.Lc = mesh::ComputeReferenceLength(smesh, comm);
    }
    iodata.NondimensionalizeInputs(smesh);
    mesh_io.push_back(
        std::make_unique<Mesh>(mesh::Partition(iodata, std::move(smesh), comm)));
  }
  SpaceOperator space_op(iodata, mesh_io);
  const auto &wp_op = space_op.GetWavePortOp();
  REQUIRE(wp_op.Size() > 0);

  // Numbers of checked true DoFs on the Dirichlet segments and off them, and on master
  // edges.
  int counts[3] = {0, 0, 0};
  for (const auto &[idx, data] : wp_op)
  {
    const auto &nd_fes = data.GetNDSpace().Get();
    const auto &h1_fes = data.GetH1Space().Get();
    const auto &port_mesh = *nd_fes.GetParMesh();
    REQUIRE(port_mesh.Nonconforming());
    const int nd_size = nd_fes.GetTrueVSize();
    std::vector<bool> nd_dbc(nd_size, false), h1_dbc(h1_fes.GetTrueVSize(), false);
    for (auto t : data.GetDbcTDofList())
    {
      if (t < nd_size)
      {
        nd_dbc[t] = true;
      }
      else
      {
        h1_dbc[t - nd_size] = true;
      }
    }

    // Segments of the Dirichlet boundary elements of the port submesh (PEC, AuxPEC and the
    // other wave ports, as in the WavePortOperator constructor), gathered from all ranks.
    // Coordinates are taken from the mesh nodes: the vertex coordinates of nonconforming
    // submeshes do not follow their vertex numbering.
    std::vector<int> dbc(iodata.boundaries.pec.attributes.begin(),
                         iodata.boundaries.pec.attributes.end());
    dbc.insert(dbc.end(), iodata.boundaries.auxpec.attributes.begin(),
               iodata.boundaries.auxpec.attributes.end());
    for (const auto &[other_idx, other_data] : iodata.boundaries.waveport)
    {
      if (other_idx != idx && other_data.active)
      {
        dbc.insert(dbc.end(), other_data.attributes.begin(), other_data.attributes.end());
      }
    }
    const int sdim = port_mesh.SpaceDimension();
    std::vector<double> segs;
    for (int be = 0; be < port_mesh.GetNBE(); be++)
    {
      if (std::find(dbc.begin(), dbc.end(), port_mesh.GetBdrAttribute(be)) == dbc.end())
      {
        continue;
      }
      mfem::Array<int> v;
      port_mesh.GetBdrElementVertices(be, v);
      for (int i : v)
      {
        double x[3];
        port_mesh.GetNode(i, x);
        segs.insert(segs.end(), x, x + sdim);
      }
    }
    int nloc = static_cast<int>(segs.size()), nproc = Mpi::Size(comm);
    std::vector<int> sizes(nproc), displs(nproc, 0);
    MPI_Allgather(&nloc, 1, MPI_INT, sizes.data(), 1, MPI_INT, comm);
    for (int r = 1; r < nproc; r++)
    {
      displs[r] = displs[r - 1] + sizes[r - 1];
    }
    std::vector<double> all_segs(displs.back() + sizes.back());
    MPI_Allgatherv(segs.data(), nloc, MPI_DOUBLE, all_segs.data(), sizes.data(),
                   displs.data(), MPI_DOUBLE, comm);
    auto OnDbc = [&](const double *x)
    {
      for (std::size_t k = 0; k < all_segs.size(); k += 2 * sdim)
      {
        const double *a = &all_segs[k], *b = &all_segs[k + sdim];
        double ab2 = 0.0, ax_ab = 0.0, ax2 = 0.0;
        for (int d = 0; d < sdim; d++)
        {
          ab2 += (b[d] - a[d]) * (b[d] - a[d]);
          ax_ab += (x[d] - a[d]) * (b[d] - a[d]);
          ax2 += (x[d] - a[d]) * (x[d] - a[d]);
        }
        const double t = ax_ab / ab2;
        if (t > -1.0e-9 && t < 1.0 + 1.0e-9 && ax2 - t * t * ab2 < 1.0e-12 * ab2)
        {
          return true;
        }
      }
      return false;
    };
    auto Check = [&](const mfem::ParFiniteElementSpace &fes, const std::vector<bool> &ess,
                     const mfem::Array<int> &dofs, bool on_dbc, bool master)
    {
      for (auto d : dofs)
      {
        const int t = fes.GetLocalTDofNumber((d >= 0) ? d : -1 - d);
        if (t < 0)
        {
          continue;
        }
        CHECK(ess[t] == on_dbc);
        counts[on_dbc ? 0 : 1]++;
        counts[2] += (on_dbc && master);
      }
    };
    const auto &edge_list = port_mesh.ncmesh->GetEdgeList();
    mfem::Array<int> v, dofs;
    mfem::Vector mid(sdim), x0(sdim), x1(sdim);
    for (int e = 0; e < port_mesh.GetNEdges(); e++)
    {
      port_mesh.GetEdgeVertices(e, v);
      port_mesh.GetNode(v[0], x0.GetData());
      port_mesh.GetNode(v[1], x1.GetData());
      add(0.5, x0, 0.5, x1, mid);
      const bool on_dbc = OnDbc(mid.GetData());
      const bool master =
          edge_list.GetMeshIdAndType(e).type == mfem::NCMesh::NCList::MeshIdType::MASTER;
      nd_fes.GetEdgeInteriorDofs(e, dofs);
      Check(nd_fes, nd_dbc, dofs, on_dbc, master);
      h1_fes.GetEdgeInteriorDofs(e, dofs);
      Check(h1_fes, h1_dbc, dofs, on_dbc, master);
    }
    for (int i = 0; i < port_mesh.GetNV(); i++)
    {
      h1_fes.GetVertexDofs(i, dofs);
      port_mesh.GetNode(i, x0.GetData());
      Check(h1_fes, h1_dbc, dofs, OnDbc(x0.GetData()), false);
    }
  }
  Mpi::GlobalSum(3, counts, comm);
  CHECK(counts[0] > 0);
  CHECK(counts[1] > 0);
  CHECK(counts[2] > 0);
}

// Wave ports crossed by an impedance, conductivity, or rational impedance sheet, or by a
// sheet which is PEC only for the port mode solve (WavePortPEC): the uncracked metal trace
// of the cpw example, which crosses the port faces. Where the sheet meets a port face, the
// port mesh has boundary elements with the attribute of the sheet, the same as for a PEC
// trace, on which the port mode solve applies the boundary condition of the sheet.
TEST_CASE("WavePortOperator-ImpedanceSheetEdges", "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  constexpr int trace_attr = 11;

  // Numbers of boundary elements of each port mesh with the attribute of the trace, with
  // the given boundary condition on the trace.
  auto CountTraceEdges = [&](const std::string &type, const json &trace_bc)
  {
    json setup = LoadCpwWaveConfig();
    setup["Model"]["CrackInternalBoundaryElements"] = false;
    auto &boundaries = setup["Boundaries"];
    REQUIRE(boundaries["PEC"]["Attributes"] == json({8, 9, trace_attr}));
    if (type != "PEC")
    {
      boundaries["PEC"]["Attributes"] = {8, 9};
      json bc = trace_bc;
      bc["Attributes"] = json::array({trace_attr});
      // WavePortPEC is one boundary, the other types are arrays of boundaries.
      boundaries[type] = (type == "WavePortPEC") ? bc : json::array({bc});
    }
    IoData iodata(setup, /*print=*/false);
    auto mesh_io = LoadScaleParMesh(iodata, comm);
    SpaceOperator space_op(iodata, mesh_io);
    std::vector<int> counts;
    for (const auto &[idx, data] : space_op.GetWavePortOp())
    {
      const auto &port_mesh = *data.GetNDSpace().Get().GetParMesh();
      int n = 0;
      for (int be = 0; be < port_mesh.GetNBE(); be++)
      {
        n += (port_mesh.GetBdrAttribute(be) == trace_attr);
      }
      Mpi::GlobalSum(1, &n, comm);
      counts.push_back(n);
    }
    return counts;
  };
  const auto pec = CountTraceEdges("PEC", {});
  REQUIRE(pec.size() == 4);
  CHECK(*std::max_element(pec.begin(), pec.end()) > 0);
  const std::pair<std::string, json> sheets[] = {
      {"Impedance", {{"Rs", 1.0e-3}, {"Ls", 1.0e-12}}},
      {"Conductivity", {{"Conductivity", 5.0e7}}},
      {"RationalImpedance", {{"Numerator", {1.0e-12, 1.0e-3}}, {"Denominator", {1.0}}}},
      {"WavePortPEC", {}}};
  for (const auto &[type, bc] : sheets)
  {
    CAPTURE(type);
    CHECK(CountTraceEdges(type, bc) == pec);
  }
}

// The TEM mode of a coaxial line filled with one material propagates with the wave number
// of the material, kₙ = ω √(μ ε(ω)), also for a frequency-dependent ε(ω). The ports of the
// uniform line of coaxial_wave_losstan, filled with a Debye or a Djordjevic-Sarkar material
// instead, against this closed form, with ε(ω) from its configured parameters. The
// discrete TEM mode of a homogeneous line is a gradient field, which the Nédélec space
// represents exactly, so it agrees to the tolerance of the mode solve. The material is
// passive, Im{ε} < 0, so the port mode must be the one which decays along the line,
// exp(-i kₙ z) with Im{kₙ} < 0, not the growing one with the same kₙ².
TEST_CASE("WavePortOperator-DispersiveCoaxialTEM", "[waveportoperator][Serial][Parallel]")
{
  const std::complex<double> i(0.0, 1.0);
  const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "coaxial";
  auto config = IoData::ParseAndValidate((dir / "wave_losstan.json").string().c_str());
  config["Model"]["Mesh"] = (dir / config["Model"]["Mesh"].get<std::string>()).string();
  config["Problem"]["Output"] = "";
  config["Domains"]["Materials"][0].erase("LossTan");
  for (auto &port : config["Boundaries"]["WavePort"])
  {
    port["EigenTol"] = 1.0e-10;
    port["KSPTol"] = 1.0e-12;
  }
  // ε(f) with f in GHz: a Debye relaxation at 10 GHz, or a Djordjevic-Sarkar material
  // between 10 MHz and 1 THz like an FR4 laminate.
  constexpr double eps_debye = 2.0, delta_debye = 1.0, tau = 0.016;  // ns
  constexpr double eps_ds = 3.8, strength = 0.1, f_lo = 0.01, f_hi = 1000.0;
  const std::vector<std::pair<json, std::function<std::complex<double>(double)>>> media = {
      {{{"HighFrequencyLimit", eps_debye},
        {"Terms",
         {{{"Type", "Debye"},
           {"DeltaPermittivity", delta_debye},
           {"RelaxationTime", tau}}}}},
       [&](double f)
       { return eps_debye + delta_debye / (1.0 + i * 2.0 * std::numbers::pi * f * tau); }},
      {{{"HighFrequencyLimit", eps_ds},
        {"Terms",
         {{{"Type", "DjordjevicSarkar"},
           {"Strength", strength},
           {"LowerFrequency", f_lo},
           {"UpperFrequency", f_hi}}}}},
       [&](double f)
       { return eps_ds + strength * std::log((i * f + f_hi) / (i * f + f_lo)); }}};
  const auto &[permittivity, eps] = media[GENERATE(0, 1)];
  CAPTURE(permittivity.dump());
  config["Domains"]["Materials"][0]["Permittivity"] = permittivity;
  IoData iodata(config, false);
  auto mesh = LoadScaleParMesh(iodata, Mpi::World());
  SpaceOperator space_op(iodata, mesh);
  auto &wave_port_op = space_op.GetWavePortOp();
  wave_port_op.SetSuppressOutput(true);
  for (const double f : {2.0, 6.0, 10.0})
  {
    const double omega = 2.0 * std::numbers::pi *
                         iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(f);
    const std::complex<double> kn_closed = omega * std::sqrt(eps(f));  // μ = 1
    REQUIRE(kn_closed.imag() < 0.0);
    for (const int port : {1, 2})
    {
      const auto kn = wave_port_op.GetWavePortKn(port, omega);
      CAPTURE(f, port, kn, kn_closed);
      CHECK(std::abs(kn - kn_closed) <= 1.0e-8 * std::abs(kn_closed));
      CHECK(kn.real() > 0.0);
      CHECK(kn.imag() < -1.0e-3 * kn.real());  // Decaying, and lossy enough to tell
    }
  }
}

// Next to a resonance, at a complex frequency, a Lorentz medium has a permittivity far
// above Re ε at the real part of the frequency. The medium here has ε∞ = 2, Δε = 1, and a
// resonance at 10 GHz with a damping of 1 GHz. On the line Im{f} = 0.5 GHz through its
// pole, ε(f) is real: 12.5 at 9.5 + 0.5i GHz and 29.0 at 9.8 + 0.5i GHz, against Re ε of
// 7.3 at 9.5 GHz and 5.5 at 9.8 GHz. The eigenmode nonlinear solve evaluates its wave
// ports at such frequencies. In the coaxial line of coaxial_wave_losstan filled with the
// medium, the TEM mode, kₙ² = ω² μ ε(ω), must converge and be the selected mode, as at
// real frequencies (WavePortOperator-DispersiveCoaxialTEM).
TEST_CASE("WavePortOperator-LorentzCoaxialTEMComplexFrequency",
          "[waveportoperator][Serial][Parallel]")
{
  const std::complex<double> i(0.0, 1.0);
  const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "coaxial";
  auto config = IoData::ParseAndValidate((dir / "wave_losstan.json").string().c_str());
  config["Model"]["Mesh"] = (dir / config["Model"]["Mesh"].get<std::string>()).string();
  config["Problem"]["Output"] = "";
  config["Domains"]["Materials"][0].erase("LossTan");
  for (auto &port : config["Boundaries"]["WavePort"])
  {
    port["EigenTol"] = 1.0e-10;
    port["KSPTol"] = 1.0e-12;
  }
  constexpr double eps_inf = 2.0, delta_eps = 1.0, f0 = 10.0, gamma = 1.0;  // f₀, γ in GHz
  config["Domains"]["Materials"][0]["Permittivity"] = {{"HighFrequencyLimit", eps_inf},
                                                       {"Terms",
                                                        {{{"Type", "Lorentz"},
                                                          {"DeltaPermittivity", delta_eps},
                                                          {"ResonanceFrequency", f0},
                                                          {"DampingFrequency", gamma}}}}};
  IoData iodata(config, false);
  auto mesh = LoadScaleParMesh(iodata, Mpi::World());
  SpaceOperator space_op(iodata, mesh);
  auto &wave_port_op = space_op.GetWavePortOp();
  wave_port_op.SetSuppressOutput(true);
  const double omega_per_GHz =
      2.0 * std::numbers::pi *
      iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(1.0);
  for (const std::complex<double> f : {9.5 + 0.5 * i, 9.8 + 0.5 * i})
  {
    const auto eps = eps_inf + delta_eps * f0 * f0 / (f0 * f0 - f * f + i * gamma * f);
    const std::complex<double> omega = omega_per_GHz * f;
    const auto kn2_closed = omega * omega * eps;  // μ = 1
    std::complex<double> kn = std::numeric_limits<double>::quiet_NaN();
    CAPTURE(f, eps, kn2_closed);
    CHECK_NOTHROW(kn = wave_port_op.GetWavePortKnComplex(1, omega));
    CAPTURE(kn * kn);
    CHECK(std::abs(kn * kn - kn2_closed) <= 1.0e-8 * std::abs(kn2_closed));
  }
}

TEST_CASE("Floquet incident wave has one watt time-averaged power",
          "[floquetport][timeaverage][Serial][Parallel]")
{
  const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression/input/floquet_lumped";
  std::ifstream input(dir / "floquet_lumped.json");
  auto setup = json::parse(input, nullptr, true, true);
  setup["Model"]["Mesh"] = (dir / setup["Model"]["Mesh"].get<std::string>()).string();
  setup["Problem"]["Output"] = "";
  IoData iodata(setup, false);
  const auto comm = Mpi::World();
  auto meshes = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, meshes);
  const double omega = iodata.solver.driven.sample_f.front();
  space_op.GetFloquetPortOp().Initialize(omega);
  const auto &port = space_op.GetFloquetPortOp().GetPort(1);
  const auto &mesh = space_op.GetNDSpace().GetParMesh();
  auto marker = mesh::AttrToMarker(mesh.bdr_attributes.Max(), port.GetAttrList());
  const double length = iodata.units.Dimensionalize<Units::ValueType::LENGTH>(1.0);
  const double area = mesh::GetSurfaceArea(mesh, marker) * length * length;
  // A normal-incidence vacuum plane wave: P = A |E_peak|² / (2 Z0) = 1 W.
  const double amplitude = iodata.units.Nondimensionalize<Units::ValueType::FIELD_E>(
      std::sqrt(2.0 * electromagnetics::Z0_ / area));
  const auto order = std::find_if(port.GetOrders().begin(), port.GetOrders().end(),
                                  [](const auto &o) { return o.m == 0 && o.n == 0; });
  REQUIRE(order != port.GetOrders().end());
  mfem::Vector field(order->e_pol[1]);  // TM at normal incidence.
  field *= amplitude;
  mfem::VectorConstantCoefficient coeff(field);
  GridFunction E(space_op.GetNDSpace(), true);
  E.Real().ProjectCoefficient(coeff);
  E.Imag() = 0.0;
  const auto S = port.GetAllSParameters(E, false).at({0, 0, false});
  CHECK_THAT(S.real(), WithinRel(1.0, 1.0e-10));
  CHECK_THAT(S.imag(), WithinAbs(0.0, 1.0e-10));
  ComplexVector e(space_op.GetNDSpace().GetTrueVSize()), rhs;
  E.Real().GetTrueDofs(e.Real());
  e.Imag() = 0.0;
  REQUIRE(space_op.GetExcitationVector2(1, omega, rhs));
  CHECK_THAT(iodata.units.Dimensionalize<Units::ValueType::POWER>(
                 std::abs(linalg::Dot(comm, e, rhs)) / (4.0 * omega)),
             WithinRel(1.0, 1.0e-10));
}

// The linear solves of a wave port mode run only on the ranks of the port, but every rank
// knows whether they converged.
TEST_CASE("WavePortOperator-Failure", "[waveportoperator][Serial][Parallel]")
{
  MPI_Comm comm = Mpi::World();
  auto config = LoadCpwWaveConfig();
  auto &unconverged = config["Boundaries"]["WavePort"][0];
  unconverged["MaxIts"] = 3;
  unconverged["KSPTol"] = 1.0e-22;
  IoData iodata(config, /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);
  auto &wp_op = space_op.GetWavePortOp();
  const double omega = 2.0 * std::numbers::pi *
                       iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(7.0);
  wp_op.GetModalCorrectionOperator(omega, space_op.GetNDSpace(), mfem::Array<int>());
  for (const auto &[idx, data] : wp_op)
  {
    const auto &[error, tol] = data.failure;
    CHECK((error > tol) == (idx == unconverged["Index"].get<int>()));
  }
}

// Wave ports for the modes of one face, each with a solve of its own, have the mode of
// their rank also above pairs of degenerate modes, of which a Krylov solver finds the
// second one from roundoff only, and are orthogonal to each other, also when the pair is
// split a bit. The circular guide has the TE11 pair, TM01 and the TE21 pair.
TEST_CASE("WavePortOperator modes of degenerate pairs",
          "[waveportoperator][Serial][Parallel]")
{
  const auto split = GENERATE(0.0, 2.0e-6);
  const auto reduced = GENERATE(false, true);
  const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "cylinder";
  auto config = IoData::ParseAndValidate((dir / "driven_wave_tm.json").string().c_str());
  config["Model"]["Mesh"] = (dir / "mesh" / "cylinder_prism.msh").string();
  config["Problem"]["Output"] = "";
  config["Solver"]["Order"] = 2;
  const double epsilon_r = 2.08;
  config["Domains"]["Materials"][0]["Permittivity"] = {epsilon_r, epsilon_r * (1.0 + split),
                                                       epsilon_r};

  // The zeros of J1', J0 and J2', the cutoff wavenumbers times the radius.
  const std::vector<double> kc_a = {1.841184, 1.841184, 2.404826, 3.054237, 3.054237};
  const double radius = 2.74e-2;
  auto &ports = config["Boundaries"]["WavePort"];
  const json port = ports[0];
  ports = json::array();
  for (int mode = 1; mode <= static_cast<int>(kc_a.size()); mode++)
  {
    ports.push_back(port);
    ports.back()["Index"] = ports.back()["Mode"] = mode;
    ports.back()["Active"] = ports.back()["Excitation"] = (mode == 1);
  }

  MPI_Comm comm = Mpi::World();
  IoData iodata(config, /*print=*/false);
  auto mesh_io = LoadScaleParMesh(iodata, comm);
  SpaceOperator space_op(iodata, mesh_io);
  auto &wp_op = space_op.GetWavePortOp();
  const double a = iodata.units.Nondimensionalize<Units::ValueType::LENGTH>(radius);
  auto GetOmega = [&](double freq)
  {
    return 2.0 * std::numbers::pi *
           iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq);
  };
  if (reduced)
  {
    // The port modes of the online sweep of an adaptive simulation.
    wp_op.ConfigureReducedModelTraining(5, 1, false);
    for (double freq = 2.9; freq < 5.0; freq += 0.5)
    {
      wp_op.PrepareFrequency(GetOmega(freq));
    }
    wp_op.EnableReducedModel(1.0e-4);
  }
  for (double freq = 3.0; freq < 5.0; freq += 0.25)
  {
    const double omega = GetOmega(freq);
    for (int mode = 1; mode <= static_cast<int>(kc_a.size()); mode++)
    {
      const auto kn = wp_op.GetWavePortKn(mode, omega);
      CAPTURE(split, reduced, freq, mode, kn);
      CHECK_THAT(a * std::sqrt(std::abs(epsilon_r * omega * omega - kn * kn)),
                 WithinRel(kc_a[mode - 1], 1.0e-2));

      // The S-parameters of the field of the mode at all ports.
      ComplexVector e;
      space_op.GetWavePortFieldVectorPrimaryEt(mode, omega, e);
      GridFunction E(space_op.GetNDSpace(), true);
      E.Real().SetFromTrueDofs(e.Real());
      E.Imag().SetFromTrueDofs(e.Imag());
      const double S = std::abs(wp_op.GetPort(mode).GetSParameter(E));
      for (int other = 1; other < mode; other++)
      {
        wp_op.GetWavePortKn(other, omega);
        CAPTURE(other);
        CHECK(std::abs(wp_op.GetPort(other).GetSParameter(E)) < 1.0e-2 * S);
      }
    }
  }
}

// The circular guide of the cylinder example, straight along z, of radius a and length 2 a,
// with the given wave ports on its ends, the attributes 2 and 3, and other boundaries.
// Along the guide, its mesh turns about the axis and moves inside of the wall, so that the
// two ends have different meshes, both without symmetry.
struct CircularGuide
{
  static constexpr double epsilon_r = 2.08;
  IoData iodata;
  std::vector<std::unique_ptr<Mesh>> mesh;
  std::unique_ptr<SpaceOperator> space_op;
  double a;

  static json MakeConfig(const json &ports, const json &boundaries)
  {
    const auto dir = fs::path(PALACE_TEST_DATA_DIR) / "regression" / "input" / "cylinder";
    auto config = IoData::ParseAndValidate((dir / "driven_wave_tm.json").string().c_str());
    config["Model"]["Mesh"] = (dir / "mesh" / "cylinder_prism.msh").string();
    config["Problem"]["Output"] = "";
    config["Solver"]["Order"] = 3;
    config["Solver"]["Linear"] = {{"Type", "Default"},
                                  {"KSPType", "GMRES"},
                                  {"Tol", 1.0e-10},
                                  {"MGMaxLevels", 1},
                                  {"ComplexCoarseSolve", true}};
    config["Boundaries"]["PEC"]["Attributes"] = {4};
    config["Boundaries"]["WavePort"] = ports;
    config["Boundaries"].update(boundaries);
    return config;
  }

  CircularGuide(const json &ports, const json &boundaries = json::object())
    : iodata(MakeConfig(ports, boundaries), /*print=*/false),
      mesh(LoadScaleParMesh(iodata, Mpi::World())),
      a(iodata.units.Nondimensionalize<Units::ValueType::LENGTH>(2.74e-2))
  {
    mfem::VectorFunctionCoefficient move(
        3,
        [this](const mfem::Vector &x, mfem::Vector &y)
        {
          const double angle = 0.4 * x(2) / a;
          const double shift = 0.15 * a * (1.0 - (x(0) * x(0) + x(1) * x(1)) / (a * a));
          y = x;
          y(0) = std::cos(angle) * x(0) - std::sin(angle) * x(1) + shift;
          y(1) = std::sin(angle) * x(0) + std::cos(angle) * x(1) - shift * x(2) / a;
        });
    mesh[0]->Get().Transform(move);
    space_op = std::make_unique<SpaceOperator>(iodata, mesh);
  }

  double GetOmega(double freq) const
  {
    return 2.0 * std::numbers::pi *
           iodata.units.Nondimensionalize<Units::ValueType::FREQUENCY>(freq);
  }
};

// The wave ports for several modes of one face absorb each of these without reflection,
// also a mode below cutoff, whose field decays to the other end of the guide. The circular
// guide has the TE11 pair and TM01, which is below cutoff at the lower frequency.
TEST_CASE("WavePortOperator several modes on one face",
          "[waveportoperator][Serial][Parallel]")
{
  const double freq = GENERATE(3.4, 2.6);
  const bool floquet = GENERATE(false, true);
  CAPTURE(freq, floquet);
  json boundaries = json::object();
  if (floquet)
  {
    boundaries["Periodic"] = {{"FloquetWaveVector", {0.3, 0.2, 0.25}},
                              {"BoundaryPairs", json::array()}};
  }
  // The first end lists its modes in the reverse order.
  constexpr int num_modes = 3;
  const std::vector<int> modes = {3, 2, 1, 1, 2, 3};
  json ports = json::array();
  for (int i = 0; i < 2 * num_modes; i++)
  {
    ports.push_back({{"Index", i + 1},
                     {"Attributes", {(i < num_modes) ? 2 : 3}},
                     {"Mode", modes[i]},
                     {"Excitation", i + 1}});
  }
  CircularGuide guide(ports, boundaries);
  const double omega = guide.GetOmega(freq), a = guide.a;
  const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);

  // The amplitude of each incident mode at the other end, |exp(-i kₙ L)|, with the zeros of
  // J1' and J0, the cutoff wavenumbers times the radius a, and L = 2 a.
  for (int j = 0; j < 2 * num_modes; j++)
  {
    const double kc = (modes[j] < 3 ? 1.841184 : 2.404826) / a;
    const double alpha =
        std::sqrt(std::max(kc * kc - guide.epsilon_r * omega * omega, 0.0));
    for (int i = 0; i < 2 * num_modes; i++)
    {
      CAPTURE(i, j, S(i, j));
      if ((i < num_modes) == (j < num_modes) || (modes[i] < 3) != (modes[j] < 3))
      {
        CHECK(std::abs(S(i, j)) < 1.0e-3);
      }
    }
    CAPTURE(j);
    CHECK_THAT(S.col(j).norm(), WithinRel(std::exp(-2.0 * a * alpha), 5.0e-3));
  }
}

// Degenerate modes on a shared port face have a direction which does not depend on the
// mesh, the frequency, or the number of processes: those of the two ends of a guide agree.
// The tolerance 1e-9 of the mode solver is well below the splitting of the modes by the
// mesh.
TEST_CASE("WavePortOperator direction of degenerate modes",
          "[waveportoperator][Serial][Parallel]")
{
  constexpr double radius = 2.74;
  auto MakePorts = [](const std::vector<int> &modes, double eig_tol)
  {
    json ports = json::array();
    for (int attr : {2, 3})
    {
      for (int mode : modes)
      {
        const auto idx = ports.size() + 1;
        ports.push_back({{"Index", idx},
                         {"Attributes", {attr}},
                         {"Mode", mode},
                         {"Excitation", idx},
                         {"EigenTol", eig_tol}});
      }
    }
    return ports;
  };
  // The path along the diameter at this angle between these parts of the radius.
  auto GetPath = [](double angle, double start, double end)
  {
    const double x = radius * std::cos(angle), y = radius * std::sin(angle);
    return json::array({{start * x, start * y, 0.0}, {end * x, end * y, 0.0}});
  };
  // The S-parameters of the modes at the first end, in the columns, for those at the other
  // end, without the phase and decay of each along the guide. There is no reflection.
  auto GetTransmission = [](CircularGuide &guide, double freq) -> Eigen::MatrixXcd
  {
    const double omega = guide.GetOmega(freq);
    const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);
    const auto n = S.rows() / 2;
    Eigen::MatrixXcd T = S.bottomLeftCorner(n, n);
    for (int j = 0; j < n; j++)
    {
      const auto kn = guide.space_op->GetWavePortOp().GetWavePortKn(j + 1, omega);
      T.col(j) *= std::exp(std::complex<double>(0.0, 2.0 * guide.a) * kn);
    }
    CAPTURE(freq, S);
    CHECK(S.topLeftCorner(n, n).cwiseAbs().maxCoeff() < 3.0e-3);
    CHECK(S.bottomRightCorner(n, n).cwiseAbs().maxCoeff() < 3.0e-3);
    return T;
  };
  SECTION("Global axes")
  {
    // The TE11 modes along x and y, at the first frequency below cutoff.
    CircularGuide guide(MakePorts({1, 2}, 1.0e-9));
    for (double freq : {1.8, 2.6, 3.4})
    {
      const auto T = GetTransmission(guide, freq);
      CAPTURE(freq, T);
      CHECK((T - Eigen::Matrix2cd::Identity()).cwiseAbs().maxCoeff() < 2.0e-3);
    }

    // Also between the cutoffs of the two modes at the first end, which the mesh separates,
    // and where one of them propagates: here only without coupling to the other direction.
    const double omega = guide.GetOmega(2.5);
    double kc2 = 0.0;
    for (int idx : {1, 2})
    {
      const auto kn = guide.space_op->GetWavePortOp().GetWavePortKn(idx, omega);
      kc2 += 0.5 * (guide.epsilon_r * omega * omega - std::real(kn * kn));
    }
    const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op,
                                            std::sqrt(kc2 / guide.epsilon_r));
    CAPTURE(S);
    CHECK(std::abs(S(1, 0)) < 0.05);
    CHECK(std::abs(S(3, 0)) < 0.05);
  }
  SECTION("Voltage path")
  {
    // A path at the other end turns the TE11 modes there, also that of the second mode
    // alone. The mode without a path is orthogonal, and positive along x, or along y if it
    // has almost no field along x.
    const auto [mode, angle, sign] = GENERATE(
        table<int, double, double>({{1, std::numbers::pi / 6.0, 1.0}, {2, 0.2, -1.0}}));
    auto ports = MakePorts({1, 2}, 1.0e-9);
    ports[1 + mode]["VoltagePath"] = GetPath(angle, -1.0, 1.0);
    CircularGuide guide(ports);
    Eigen::Matrix2d T0;
    T0.row(mode - 1) << std::cos(angle), std::sin(angle);
    T0.row(2 - mode) << sign * std::sin(angle), -sign * std::cos(angle);
    for (double freq : {1.8, 3.4})
    {
      const auto T = GetTransmission(guide, freq);
      CAPTURE(mode, angle, freq, T);
      CHECK((T - T0).cwiseAbs().maxCoeff() < 2.0e-3);
    }
  }
  SECTION("Modes without a mean field")
  {
    // The TE21 modes, with the direction of a path from the axis at each end for the first
    // one. The path gives the other one its direction too, but at 45 degrees no sign. The
    // second one also warns if the first one has no wave port.
    auto GetWarnings = [&](const json &ports, const std::function<void(CircularGuide &)> &f)
    {
      const std::string warning = "no mean electric field along a global axis";
      CircularGuide guide(ports);
      const auto out = test::CaptureStdout([&] { f(guide); });
      int count = 0;
      for (auto pos = out.find(warning); pos != std::string::npos;
           pos = out.find(warning, pos + 1))
      {
        count++;
      }
      return Mpi::Root(Mpi::World()) ? count : -1;
    };
    auto Prepare = [](CircularGuide &guide)
    {
      for (double freq : {3.4, 4.2})  // Below and above cutoff
      {
        guide.space_op->GetWavePortOp().PrepareFrequency(guide.GetOmega(freq));
      }
    };
    auto ports = MakePorts({4, 5}, 1.0e-9);
    const auto other_ports = MakePorts({1, 5}, 1.0e-9);
    for (const auto &no_path : {ports, other_ports})
    {
      // One warning for each port face.
      const int count = GetWarnings(no_path, Prepare);
      CHECK((count == 2 || count < 0));
    }
    const std::vector<double> angle = {0.2, 0.7};
    ports[0]["VoltagePath"] = GetPath(angle[0], 0.0, 1.0);
    ports[2]["VoltagePath"] = GetPath(angle[1], 0.0, 1.0);
    std::vector<Eigen::MatrixXcd> transmission;
    CHECK(GetWarnings(ports,
                      [&](CircularGuide &guide)
                      {
                        for (double freq : {3.4, 4.2})
                        {
                          transmission.push_back(GetTransmission(guide, freq));
                        }
                      }) <= 0);
    // The second mode is the first one turned by 45 degrees against the path at each end,
    // by the sign convention of all modes.
    const double c = std::cos(2.0 * (angle[1] - angle[0]));
    const double d = std::sin(2.0 * (angle[1] - angle[0]));
    for (const auto &T : transmission)
    {
      CAPTURE(T, c, d);
      CHECK((T - Eigen::Matrix2d{{c, -d}, {d, c}}).cwiseAbs().maxCoeff() < 5.0e-3);
    }
    ports[2]["VoltagePath"] = GetPath(0.25 * std::numbers::pi, 0.0, 1.0);
    const int count = GetWarnings(ports, Prepare);
    CHECK((count == 1 || count < 0));
  }
  SECTION("TE and TM modes")
  {
    // The TM11 modes along x and y and the TE01 mode, which are degenerate. Below cutoff,
    // the reactions of the TE and TM modes have opposite signs.
    const double eig_tol = GENERATE(1.0e-9, 1.0e-4);
    auto GetAzimuthalPath = [](double angle)
    {
      const double x = 0.5 * radius * std::cos(angle), y = 0.5 * radius * std::sin(angle);
      return json::array(
          {{x + 0.1 * y, y - 0.1 * x, 0.0}, {x - 0.1 * y, y + 0.1 * x, 0.0}});
    };
    auto ports = MakePorts({6, 7, 8}, eig_tol);
    for (int i : {0, 3})
    {
      ports[i]["VoltagePath"] = GetPath(0.0, 0.0, 0.45);
      ports[i + 1]["VoltagePath"] = GetPath(0.5 * std::numbers::pi, 0.0, 0.45);
      ports[i + 2]["VoltagePath"] = GetAzimuthalPath(0.0);
    }
    CircularGuide guide(ports);
    for (double freq : {4.4, 5.0})
    {
      const auto T = GetTransmission(guide, freq);
      CAPTURE(freq, T);
      CHECK((T - Eigen::Matrix3cd::Identity()).cwiseAbs().maxCoeff() < 2.0e-2);
    }

    // The TE01 mode has the strongest voltage along all azimuthal paths, and the TM11 modes
    // have one too. A combination of both would differ between the ends.
    ports = MakePorts({1, 6}, eig_tol);
    ports[1]["VoltagePath"] = GetAzimuthalPath(0.0);
    ports[3]["VoltagePath"] = GetAzimuthalPath(0.5 * std::numbers::pi);
    CircularGuide other_guide(ports);
    for (double freq : {4.4, 5.0})
    {
      const auto T = GetTransmission(other_guide, freq);
      CAPTURE(freq, T);
      CHECK((T - Eigen::Matrix2cd::Identity()).cwiseAbs().maxCoeff() < 2.0e-2);
    }
  }
  SECTION("Modes without a wave port")
  {
    // The mode solver also finds the modes which are degenerate with the last one of a wave
    // port, here the modes 7 and 8, since the last one is a combination of all of them.
    std::vector<std::string> solver_types;
#if defined(PALACE_WITH_SLEPC)
    solver_types.emplace_back("SLEPc");
#endif
#if defined(PALACE_WITH_ARPACK)
    solver_types.emplace_back("ARPACK");
#endif
    for (const auto &solver_type : solver_types)
    {
      auto ports = MakePorts({1, 6}, 1.0e-9);
      for (auto &port : ports)
      {
        port["SolverType"] = solver_type;
      }
      CircularGuide guide(ports);
      auto &wp_op = guide.space_op->GetWavePortOp();
      wp_op.PrepareFrequency(guide.GetOmega(5.0));
      for (int idx : {1, 3})
      {
        const auto groups = wp_op.GetPort(idx).GetModeSolver().GetDegenerateGroups();
        CAPTURE(solver_type, idx, groups);
        CHECK((groups.empty() ||  // On a process without unknowns of the port
               std::ranges::find(groups, std::vector<int>{5, 6, 7}) != groups.end()));
      }
    }
  }
}

// A straight guide along z with the cross-section 1 x height and with one layer of elements
// for each entry of materials, which gives the material of an element from its center in
// the cross-section, of these relative permittivities and loss tangents. The wave ports at
// z = 0 have the modes from first_mode, those at the other end, if it is not shorted, the
// same modes, and each has its own excitation. The first wave port can have a voltage path.
struct InhomogeneousGuide
{
  struct Options
  {
    int num_modes, first_mode = 1;
    bool shorted = false;
    double height = 0.8;
    int ny = 4, order = 3;  // The number of elements along the height, and their order
    json voltage_path = json();
  };
  static constexpr double dz = 0.25;
  IoData iodata;
  std::vector<std::unique_ptr<Mesh>> mesh;
  std::unique_ptr<SpaceOperator> space_op;

  static json MakeConfig(const std::vector<std::pair<double, double>> &permittivity,
                         const Options &options)
  {
    json config;
    config["Problem"] = {{"Type", "Driven"}, {"Output", ""}};
    config["Model"] = {{"Mesh", "test.msh"}};
    for (const auto &[epsilon_r, loss_tan] : permittivity)
    {
      auto &materials = config["Domains"]["Materials"];
      materials.push_back({{"Attributes", {materials.size() + 1}},
                           {"Permittivity", epsilon_r},
                           {"LossTan", loss_tan}});
    }
    config["Boundaries"]["PEC"]["Attributes"] = {2, 3, 4, 5};
    if (options.shorted)
    {
      config["Boundaries"]["PEC"]["Attributes"].push_back(6);
    }
    for (int i = 0; i < (options.shorted ? 1 : 2) * options.num_modes; i++)
    {
      config["Boundaries"]["WavePort"].push_back(
          {{"Index", i + 1},
           {"Attributes", {(i < options.num_modes) ? 1 : 6}},
           {"Mode", i % options.num_modes + options.first_mode},
           {"Excitation", i + 1},
           {"EigenTol", 1.0e-9}});
    }
    if (!options.voltage_path.is_null())
    {
      config["Boundaries"]["WavePort"][0]["VoltagePath"] = options.voltage_path;
    }
    config["Solver"] = {{"Order", options.order},
                        {"Driven", {{"Samples", {{{"Type", "Point"}, {"Freq", {1.0}}}}}}},
                        {"Linear",
                         {{"KSPType", "GMRES"},
                          {"Tol", 1.0e-10},
                          {"MGMaxLevels", 1},
                          {"ComplexCoarseSolve", true}}}};
    return config;
  }

  InhomogeneousGuide(const std::vector<std::pair<double, double>> &permittivity,
                     const std::vector<std::function<int(double, double)>> &materials,
                     const Options &options)
    : iodata(MakeConfig(permittivity, options), /*print=*/false)
  {
    iodata.CheckConfiguration();
    const int nz = static_cast<int>(materials.size());
    auto box = mfem::Mesh::MakeCartesian3D(4, options.ny, nz, mfem::Element::HEXAHEDRON,
                                           1.0, options.height, nz * dz);
    mfem::Vector center(3);
    for (int e = 0; e < box.GetNE(); e++)
    {
      box.GetElementCenter(e, center);
      box.SetAttribute(e,
                       materials[static_cast<int>(center(2) / dz)](center(0), center(1)));
    }
    box.SetAttributes();
    mesh.push_back(
        std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(Mpi::World(), box)));
    space_op =
        std::make_unique<SpaceOperator>(iodata.solver, iodata.domains, iodata.boundaries,
                                        iodata.problem.type, iodata.units, mesh);
  }
};

// The modes of a guide which is partly filled are hybrid, and their transverse fields are
// not orthogonal to each other. With the dielectric in one corner and without losses, the
// modes 2 and 3 below cutoff are a pair of complex modes, which carry no power.
TEST_CASE("WavePortOperator several hybrid modes on one face",
          "[waveportoperator][Serial][Parallel]")
{
  const auto [corner, loss_tan] =
      GENERATE(table<bool, double>({{false, 0.0}, {false, 0.1}, {true, 0.0}}));
  CAPTURE(corner, loss_tan);
  const double omega = corner ? 2.2 : 4.0;
  const int num_modes = corner ? 3 : 4;
  auto GetMaterial = [filled_corner = corner](double x, double y)
  { return (y < 0.4 && (!filled_corner || x < 0.5)) ? 1 : 2; };
  InhomogeneousGuide guide({{corner ? 6.0 : 4.0, loss_tan}, {1.0, 0.0}},
                           {GetMaterial, GetMaterial}, {.num_modes = num_modes});
  auto &wp_op = guide.space_op->GetWavePortOp();
  const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);
  if (corner)
  {
    const auto kn = wp_op.GetWavePortKn(2, omega);
    REQUIRE(kn.real() > 0.1);
    REQUIRE(std::abs(wp_op.GetWavePortKn(3, omega) + std::conj(kn)) < 1.0e-6);
  }
  for (int j = 0; j < 2 * num_modes; j++)
  {
    const auto kn = wp_op.GetWavePortKn(j + 1, omega);
    for (int i = 0; i < 2 * num_modes; i++)
    {
      const bool same_mode = (i % num_modes == j % num_modes) && i != j;
      CAPTURE(i, j, kn, S(i, j));
      CHECK_THAT(std::abs(S(i, j)),
                 WithinAbs(same_mode ? std::exp(kn.imag() * 2.0 * guide.dz) : 0.0, 1.0e-3));
    }
  }
}

// Different modes of a partly filled guide can have almost the same propagation constant at
// a frequency, where they cross, or where two modes below cutoff are about to merge to a
// pair of complex modes. They have no common direction: a voltage path there does not
// combine them, and they arrive at the other end, without a path, as one mode each.
TEST_CASE("WavePortOperator different modes with close propagation constants",
          "[waveportoperator][Serial][Parallel]")
{
  const auto [epsilon_r, omega] =
      GENERATE(table<double, double>({{10.0, 4.88}, {2.0, 3.16}}));
  auto Guide = [](double, double y) { return (y < 0.4) ? 1 : 2; };
  const json path = {{0.1, 0.05, 0.0}, {0.6, 0.7, 0.0}};
  InhomogeneousGuide guide({{epsilon_r, 0.0}, {1.0, 0.0}}, {Guide, Guide},
                           {.num_modes = 2, .first_mode = 3, .voltage_path = path});
  auto &wp_op = guide.space_op->GetWavePortOp();
  const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);
  const auto kn = wp_op.GetWavePortKn(1, omega), other_kn = wp_op.GetWavePortKn(2, omega);
  REQUIRE(std::abs(kn * kn - other_kn * other_kn) < 1.0e-3 * omega * omega);
  const double T = std::exp(kn.imag() * 2.0 * guide.dz);
  for (int i = 0; i < 4; i++)
  {
    for (int j = 0; j < 2; j++)
    {
      CAPTURE(epsilon_r, i, j, kn, other_kn, S);
      const double magnitude = std::abs(S(i, j));
      CHECK(std::min(magnitude, (i < 2) ? magnitude : std::abs(magnitude - T)) < 0.05 * T);
    }
  }
}

// The first two modes of a square guide with a dielectric of a high permittivity around an
// air rod are degenerate. The elements, which are not square, split them, by a part of
// their squared cutoff wavenumber, far above the squared wavenumber of air, also close to
// cutoff.
TEST_CASE("WavePortOperator degenerate modes split by the mesh close to cutoff",
          "[waveportoperator][Serial][Parallel]")
{
  auto Guide = [](double x, double y)
  { return (std::abs(x - 0.5) < 0.25 && std::abs(y - 0.5) < 0.25) ? 2 : 1; };
  InhomogeneousGuide guide({{80.0, 0.0}, {1.0, 0.0}}, {Guide},
                           {.num_modes = 2, .height = 1.0, .ny = 8, .order = 2});
  auto &wp_op = guide.space_op->GetWavePortOp();
  bool below = false, above = false;
  for (double omega = 0.52; omega < 0.62; omega += 0.005)
  {
    const auto kn = wp_op.GetWavePortKn(1, omega);
    (std::abs(kn.imag()) > std::abs(kn.real()) ? below : above) = true;
    const auto groups = wp_op.GetPort(1).GetModeSolver().GetDegenerateGroups();
    CAPTURE(omega, kn, groups);
    CHECK((groups.empty() ? wp_op.GetPort(1).GetNDSpace().GetTrueVSize() == 0
                          : groups.front() == std::vector<int>{0, 1}));
  }
  CHECK(below);
  CHECK(above);
}

// In front of an obstacle in a shorted guide, the propagating modes return the power which
// they bring. This needs the outgoing root of kₙ² for all modes, also for a pair of complex
// modes with Re{kₙ²} > 0, and at the higher frequencies for a backward wave, mode 3.
TEST_CASE("WavePortOperator outgoing modes of an inhomogeneous guide",
          "[waveportoperator][Serial][Parallel]")
{
  auto Guide = [](double x, double y) { return (x < 0.5 && y < 0.4) ? 1 : 2; };
  auto Obstacle = [](double x, double y) { return (x > 0.25 && y < 0.6) ? 3 : 2; };
  const std::vector<std::pair<double, double>> permittivity = {
      {6.0, 0.0}, {1.0, 0.0}, {3.0, 0.0}};
  auto GetPower = [](const Eigen::MatrixXcd &S, const std::vector<int> &propagating, int j)
  {
    double power = 0.0;
    for (int i : propagating)
    {
      power += std::norm(S(i, j));
    }
    return power;
  };
  SECTION("All propagating modes")
  {
    const bool backward = GENERATE(false, true);
    const double omega = backward ? 2.745 : 2.68;
    InhomogeneousGuide guide(permittivity, {Guide, Guide, Obstacle, Obstacle},
                             {.num_modes = 6, .shorted = true});
    auto &wp_op = guide.space_op->GetWavePortOp();
    const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);
    std::vector<int> propagating;
    for (int i = 0; i < 6; i++)
    {
      const auto kn = wp_op.GetWavePortKn(i + 1, omega);
      CAPTURE(backward, i, kn);
      CHECK(kn.imag() < 1.0e-6);
      if (std::abs(kn.imag()) < 1.0e-6)
      {
        propagating.push_back(i);
      }
      CHECK(((i == 2) ? kn.real() < -0.1 : (i > 2 || kn.real() > 0.1)));
    }
    CHECK(propagating.size() == (backward ? 3 : 1));
    for (int j : propagating)
    {
      CAPTURE(backward, j);
      CHECK_THAT(GetPower(S, propagating, j), WithinAbs(1.0, 1.0e-2));
    }
  }
  SECTION("Only the backward wave and a mode below cutoff")
  {
    // The port face absorbs the modes which are not listed, or at least does not amplify
    // them, also with a backward wave as the lowest listed mode.
    InhomogeneousGuide guide(permittivity, {Guide, Guide, Obstacle, Obstacle},
                             {.num_modes = 2, .first_mode = 3, .shorted = true});
    const double omega = 2.766;
    const auto S = SolveWavePortSParameters(guide.iodata, *guide.space_op, omega);
    REQUIRE(guide.space_op->GetWavePortOp().GetWavePortKn(1, omega).real() < -0.1);
    CHECK(GetPower(S, {0}, 0) < 1.0);

    // The port face is still matched to the backward wave itself.
    InhomogeneousGuide straight(permittivity, {Guide, Guide},
                                {.num_modes = 2, .first_mode = 3});
    const auto S0 = SolveWavePortSParameters(straight.iodata, *straight.space_op, omega);
    CHECK_THAT(std::abs(S0(0, 0)), WithinAbs(0.0, 1.0e-3));
    CHECK_THAT(std::abs(S0(2, 0)), WithinAbs(1.0, 1.0e-3));
  }
  SECTION("Order of complex modes")
  {
    // The modes of a pair are at the same distance from the target for Re{kₙ²} > 0, but
    // have the same order at all frequencies, also for two pairs which are degenerate.
    const bool square = GENERATE(false, true);
    auto Rod = [](double x, double y)
    { return (std::abs(x - 0.5) < 0.25 && std::abs(y - 0.5) < 0.25) ? 1 : 2; };
    InhomogeneousGuide guide({{square ? 20.0 : 6.0, 0.0}, {1.0, 0.0}},
                             {square ? std::function<int(double, double)>(Rod) : Guide},
                             {.num_modes = 4, .height = square ? 1.0 : 0.8});
    auto &wp_op = guide.space_op->GetWavePortOp();
    const double omega0 = square ? 1.73 : 2.67;
    const int first = square ? 1 : 2, num = square ? 2 : 1;
    for (double omega = omega0; omega < omega0 + 0.06; omega += 0.005)
    {
      for (int i = first; i < first + num; i++)
      {
        const auto kn = wp_op.GetWavePortKn(i, omega);
        const auto kn_partner = wp_op.GetWavePortKn(i + num, omega);
        CAPTURE(square, omega, i, kn, kn_partner);
        CHECK(kn.real() > 0.1);
        CHECK(kn.imag() < -0.1);
        CHECK(std::abs(kn_partner + std::conj(kn)) < 1.0e-3);
      }
    }
  }
}

// Wave ports which cannot share a face stop with an error.
TEST_CASE("WavePortOperator wave ports which cannot share a face",
          "[waveportoperator][Serial][Parallel]")
{
  json config;
  config["Problem"] = {{"Type", "Driven"}, {"Output", ""}};
  config["Model"] = {{"Mesh", "test.msh"}};
  config["Domains"]["Materials"] = {{{"Attributes", {1}}}};
  config["Boundaries"]["WavePort"] = {
      {{"Index", 1}, {"Attributes", {1, 2}}, {"Excitation", true}},
      {{"Index", 2}, {"Attributes", {2, 1}}, {"Mode", 2}}};
  config["Solver"] = {{"Order", 1},
                      {"Driven", {{"Samples", {{{"Type", "Point"}, {"Freq", {1.0}}}}}}}};
  auto box = mfem::Mesh::MakeCartesian3D(2, 2, 2, mfem::Element::HEXAHEDRON);
  for (int be = 0; be < box.GetNBE(); be++)
  {
    // The face z = 0 has the attributes 1 and 2, the others the attribute 3.
    const int attr = box.GetBdrAttribute(be);
    box.SetBdrAttribute(be, (attr == 1) ? 1 + be % 2 : 3);
  }
  box.SetAttributes();
  std::vector<std::unique_ptr<Mesh>> mesh;
  mesh.push_back(
      std::make_unique<Mesh>(std::make_unique<mfem::ParMesh>(Mpi::World(), box)));
  auto Construct = [&](const std::function<void(IoData &, config::WavePortData &)> &change)
  {
    IoData iodata(config, /*print=*/false);
    change(iodata, iodata.boundaries.waveport.at(2));
    SpaceOperator space_op(iodata.solver, iodata.domains, iodata.boundaries,
                           iodata.problem.type, iodata.units, mesh);
  };
  CHECK_NOTHROW(Construct([](IoData &, config::WavePortData &) {}));
  CHECK_NOTHROW(Construct(
      [](IoData &iodata, config::WavePortData &)
      {
        // The same size, which is the default for the second mode, and an inactive wave
        // port for a third mode between the two.
        auto &ports = iodata.boundaries.waveport;
        ports.at(1).max_size = ports.at(2).max_size = 17;
        ports.emplace(3, ports.at(2));
        ports.at(2).mode_idx = 3;
        ports.at(2).active = false;
      }));
  CHECK_NOTHROW(Construct(
      [](IoData &iodata, config::WavePortData &port)
      {
        port.active = false;
        port.eig_tol = 1.0e-8;
        iodata.solver.driven.adaptive_tol = 1.0e-3;
      }));
  CHECK_THROWS_WITH(
      Construct([](IoData &, config::WavePortData &port) { port.attributes = {2}; }),
      ContainsSubstring("only some of their attributes"));
  CHECK_THROWS_WITH(
      Construct([](IoData &, config::WavePortData &port) { port.mode_idx = 1; }),
      ContainsSubstring("the same \"Mode\""));
  CHECK_THROWS_WITH(
      Construct([](IoData &, config::WavePortData &port) { port.eig_tol = 1.0e-8; }),
      ContainsSubstring("different settings"));
  CHECK_THROWS_WITH(
      Construct([](IoData &, config::WavePortData &port) { port.max_size = 40; }),
      ContainsSubstring("different settings"));
  CHECK_THROWS_WITH(Construct([](IoData &iodata, config::WavePortData &)
                              { iodata.solver.driven.adaptive_tol = 1.0e-3; }),
                    ContainsSubstring("uniform frequency sweep"));
  CHECK_THROWS_WITH(Construct([](IoData &iodata, config::WavePortData &)
                              { iodata.problem.type = ProblemType::EIGENMODE; }),
                    ContainsSubstring("uniform frequency sweep"));
}
