// BSD-3-Clause
#pragma once

#include "crocoddyl/multibody/contacts/contact-rolling.hpp"
#include "crocoddyl/multibody/implicit-constraint-base.hpp"

namespace crocoddyl {

/** Adapt a rolling sole to the implicit constraint stack.
 *
 * The undamped forward solver needs independent rows. A released lateral
 * direction is omitted from the KKT system and restored as zero force.
 * Choose the mode before construction and rebuild the stack to change it.
 */
template <typename _Scalar>
class ImplicitConstraintModelRollingTpl
    : public ImplicitConstraintModelAbstractTpl<_Scalar> {
 public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CROCODDYL_DERIVED_CAST(ImplicitConstraintModelBase,
                         ImplicitConstraintModelRollingTpl)
  using Scalar = _Scalar;
  using Base = ImplicitConstraintModelAbstractTpl<Scalar>;
  using Rolling = ContactModelRollingTpl<Scalar>;
  using AbstractData = ImplicitConstraintDataAbstractTpl<Scalar>;
  using VectorXs = typename Base::VectorXs;
  struct Data : AbstractData {
    Data(ImplicitConstraintModelRollingTpl* model,
         pinocchio::DataTpl<Scalar>* pin)
        : AbstractData(model, pin),
          contact(model->rolling_->createData(pin)),
          wrench(VectorXs::Zero(5)) {
      this->frame = contact->frame;
      this->jMf = contact->jMf;
      this->fXj = contact->fXj;
    }
    std::shared_ptr<ContactDataAbstractTpl<Scalar>> contact;
    VectorXs wrench;
  };

  explicit ImplicitConstraintModelRollingTpl(const Rolling& rolling)
      : Base(rolling.get_state(), rolling.get_type(),
             rolling.get_lateral_free() ? 4 : 5, rolling.get_nu()),
        rolling_(std::make_shared<Rolling>(rolling)) {
    this->id_ = rolling.get_id();
  }

  std::shared_ptr<AbstractData> createData(
      pinocchio::DataTpl<Scalar>* const pin) override {
    return std::make_shared<Data>(this, pin);
  }

  void calc(const std::shared_ptr<AbstractData>& data,
            const Eigen::Ref<const VectorXs>& x) override {
    auto& d = static_cast<Data&>(*data);
    rolling_->calc(d.contact, x);
    for (std::size_t i = 0; i < this->nc_; ++i) {
      d.Jc.row(i) = d.contact->Jc.row(row(i));
      d.a0[i] = d.contact->a0[row(i)];
    }
  }

  void calcDiff(const std::shared_ptr<AbstractData>& data,
                const Eigen::Ref<const VectorXs>& x) override {
    auto& d = static_cast<Data&>(*data);
    rolling_->calcDiff(d.contact, x);
    for (std::size_t i = 0; i < this->nc_; ++i) {
      d.da0_dx.row(i) = d.contact->da0_dx.row(row(i));
    }
  }

  void updateForce(const std::shared_ptr<AbstractData>& data,
                   const Eigen::Ref<const VectorXs>& force) override {
    if (static_cast<std::size_t>(force.size()) != this->nc_)
      throw_pretty("Rolling contact force has wrong dimension");
    auto& d = static_cast<Data&>(*data);
    for (std::size_t i = 0; i < this->nc_; ++i) d.wrench[row(i)] = force[i];
    rolling_->updateForce(d.contact, d.wrench);
    d.f = d.contact->f;
    d.fext = d.contact->fext;
    d.dtau_dq = d.contact->dtau_dq;
  }

  template <typename NewScalar>
  ImplicitConstraintModelRollingTpl<NewScalar> cast() const {
    return ImplicitConstraintModelRollingTpl<NewScalar>(
        rolling_->template cast<NewScalar>());
  }

 private:
  std::size_t row(std::size_t i) const {
    return this->nc_ == 4 && i != 0 ? i + 1 : i;
  }
  std::shared_ptr<Rolling> rolling_;
};

using ImplicitConstraintModelRolling =
    ImplicitConstraintModelRollingTpl<double>;
}  // namespace crocoddyl
