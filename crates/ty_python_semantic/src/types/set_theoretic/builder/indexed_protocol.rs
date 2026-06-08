use super::{InnerIntersectionBuilder, IntersectionBuilder};
use crate::types::Type;
use crate::types::tuple::{TupleSpec, TupleSpecBuilder, TupleType};
use crate::types::visitor::any_over_type;
use crate::{Db, FxOrderMap, FxOrderSet};
use rustc_hash::FxHashSet;

/// Return whether tuple or protocol elements can be refined set-theoretically.
///
/// Dynamic types can be hidden behind aliases, so checking only the top-level types is insufficient.
fn all_elements_are_static(db: &dyn Db, elements: &[Type<'_>]) -> bool {
    elements
        .iter()
        .all(|element| !any_over_type(db, *element, true, |ty| ty.is_dynamic()))
}

/// Build an intersection used while planning indexed-protocol complements.
///
/// Planning can simplify ordinary intersections, but must leave nested indexed-protocol
/// complements symbolic so that tuple materialization remains owned by the outer plan.
fn build_indexed_protocol_planning_intersection<'db>(
    db: &'db dyn Db,
    positives: impl IntoIterator<Item = Type<'db>>,
    negatives: impl IntoIterator<Item = Type<'db>>,
) -> Type<'db> {
    let mut builder = IntersectionBuilder::new(db).positive_elements(positives);
    for negative in negatives {
        builder = builder.add_negative(negative);
    }
    builder.build_without_indexed_protocol_distribution()
}

/// Limit the total number of intersection alternatives produced by tuple protocol complements.
const MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES: usize = 128;

#[derive(Debug, Eq, PartialEq)]
enum TupleProtocolComplementPlan<'db> {
    NotApplicable,
    ExceedsLimit,
    Unchanged,
    Eliminated,
    Alternatives(Vec<(usize, Type<'db>)>),
}

enum InnerIndexedProtocolComplementPlan<'db> {
    Unchanged,
    Eliminated,
    Alternatives {
        tuple_changes: Vec<Vec<(usize, usize, Type<'db>)>>,
    },
}

struct IndexedProtocolConstraint<'db> {
    protocol: Type<'db>,
    elements: Box<[Type<'db>]>,
}

struct TupleReplacementPlan<'db> {
    positive_index: usize,
    elements: Vec<Type<'db>>,
}

struct InnerIndexedProtocolComplementsPlan<'db> {
    handled_protocols: FxOrderSet<Type<'db>>,
    alternatives: Vec<Vec<TupleReplacementPlan<'db>>>,
}

/// Refine a tuple specialization using finite indexed constraints from a protocol.
///
/// Returns `None` when `ty` is not a tuple specialization, `Some(Never)` when the tuple shape is
/// disjoint from the protocol, and the refined tuple type otherwise.
///
/// This intentionally assumes that tuple subclasses preserve the relationship between iteration
/// and indexing provided by the builtin `tuple` class. A tuple subclass can override `__iter__` so
/// that a sequence pattern observes different element types than inherited indexing does, making
/// this refinement unsound for that subclass. We accept this limitation to retain precise
/// narrowing for ordinary tuple annotations.
fn refine_tuple_with_indexed_protocol<'db>(
    db: &'db dyn Db,
    ty: Type<'db>,
    protocol_elements: &[Type<'db>],
) -> Option<Type<'db>> {
    if !all_elements_are_static(db, protocol_elements) {
        return None;
    }

    let Type::NominalInstance(instance) = ty else {
        return None;
    };

    let tuple = instance.own_tuple_spec(db)?;
    if !all_elements_are_static(db, tuple.all_elements()) {
        return None;
    }

    let protocol_tuple = TupleSpec::heterogeneous(protocol_elements.iter().copied());
    let Some(refined) = TupleSpecBuilder::from(tuple.as_ref()).intersect(db, &protocol_tuple)
    else {
        return Some(Type::Never);
    };

    Some(Type::tuple(TupleType::new(db, &refined.build())))
}

pub(super) fn refine_tuple_protocol_intersection<'db>(
    db: &'db dyn Db,
    left: Type<'db>,
    right: Type<'db>,
) -> Option<Type<'db>> {
    let ((Type::ProtocolInstance(protocol), tuple) | (tuple, Type::ProtocolInstance(protocol))) =
        (left, right)
    else {
        return None;
    };
    let indexed = protocol.finite_indexed_constraint(db)?;
    refine_tuple_with_indexed_protocol(db, tuple, &indexed)
}

/// Plan subtraction of finite indexed constraints from a fixed-length tuple type.
///
/// The plan records only the tuple positions that differ in each alternative. This lets callers
/// count alternatives without constructing complete tuple types.
fn plan_indexed_protocol_complement<'db>(
    db: &'db dyn Db,
    ty: Type<'db>,
    protocol_elements: &[Type<'db>],
    max_alternatives: usize,
) -> TupleProtocolComplementPlan<'db> {
    if !all_elements_are_static(db, protocol_elements) {
        return TupleProtocolComplementPlan::NotApplicable;
    }

    let Type::NominalInstance(instance) = ty else {
        return TupleProtocolComplementPlan::NotApplicable;
    };
    let Some(tuple) = instance.own_tuple_spec(db) else {
        return TupleProtocolComplementPlan::NotApplicable;
    };
    let TupleSpec::Fixed(tuple) = tuple.as_ref() else {
        return TupleProtocolComplementPlan::NotApplicable;
    };
    if !all_elements_are_static(db, tuple.all_elements()) {
        return TupleProtocolComplementPlan::NotApplicable;
    }

    if tuple.len() != protocol_elements.len() {
        return TupleProtocolComplementPlan::Unchanged;
    }

    let mut remaining_elements = Vec::new();
    for (index, (element, protocol_element)) in tuple
        .all_elements()
        .iter()
        .zip(protocol_elements)
        .enumerate()
    {
        if element.is_disjoint_from(db, *protocol_element) {
            return TupleProtocolComplementPlan::Unchanged;
        }
        if element.is_subtype_of(db, *protocol_element) {
            continue;
        }

        let remaining_element =
            build_indexed_protocol_planning_intersection(db, [*element], [*protocol_element]);
        if remaining_element.is_never() {
            continue;
        }
        if remaining_elements.len() == max_alternatives {
            return TupleProtocolComplementPlan::ExceedsLimit;
        }
        remaining_elements.push((index, remaining_element));
    }

    if remaining_elements.is_empty() {
        TupleProtocolComplementPlan::Eliminated
    } else {
        TupleProtocolComplementPlan::Alternatives(remaining_elements)
    }
}

impl<'db> IntersectionBuilder<'db> {
    pub(super) fn distribute_indexed_protocol_negatives(self) -> Self {
        let protocols = self.indexed_protocol_constraints();
        if protocols.is_empty() {
            return self;
        }
        let Ok(branch_plans) = self.plan_indexed_protocol_complements(&protocols) else {
            return self;
        };

        let db = self.db;
        Self {
            db,
            intersections: self
                .intersections
                .into_iter()
                .zip(branch_plans)
                .flat_map(|(inner, branch_plan)| {
                    if let Some(branch_plan) = branch_plan {
                        inner.materialize_indexed_protocol_complements(db, branch_plan)
                    } else {
                        vec![inner]
                    }
                })
                .collect(),
        }
    }

    fn indexed_protocol_constraints(&self) -> Vec<IndexedProtocolConstraint<'db>> {
        let mut seen_protocols = FxHashSet::default();
        let mut constraints = Vec::new();

        for negative in self
            .intersections
            .iter()
            .flat_map(|inner| inner.negative.iter())
        {
            let Type::ProtocolInstance(protocol) = negative else {
                continue;
            };
            if !seen_protocols.insert(*negative) {
                continue;
            }
            let Some(elements) = protocol.finite_indexed_constraint(self.db) else {
                continue;
            };
            if !all_elements_are_static(self.db, &elements) {
                continue;
            }
            constraints.push(IndexedProtocolConstraint {
                protocol: *negative,
                elements,
            });
        }

        // Synthesized protocols are interned in source order. Sort by their displayed indexed
        // constraints so materialization order does not depend on negative insertion order.
        constraints.sort_by_cached_key(|constraint| {
            constraint
                .elements
                .iter()
                .map(|element| element.display(self.db).to_string())
                .collect::<Box<[_]>>()
        });
        constraints
    }

    fn plan_indexed_protocol_complements(
        &self,
        protocols: &[IndexedProtocolConstraint<'db>],
    ) -> Result<Vec<Option<InnerIndexedProtocolComplementsPlan<'db>>>, ()> {
        let mut total_alternatives = 0usize;
        let mut total_materializations = 0usize;
        let mut branches = Vec::with_capacity(self.intersections.len());
        for inner in &self.intersections {
            if inner.positive.contains(&Type::Never) {
                branches.push(None);
                continue;
            }
            let plan = inner.plan_indexed_protocol_complements(
                self.db,
                protocols,
                MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES,
            )?;
            total_alternatives = total_alternatives
                .saturating_add(plan.as_ref().map_or(1, |plan| plan.alternatives.len()));
            total_materializations =
                total_materializations.saturating_add(plan.as_ref().map_or(0, |plan| {
                    plan.alternatives.iter().map(Vec::len).sum::<usize>()
                }));
            if total_alternatives > MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES
                || total_materializations > MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES
            {
                return Err(());
            }
            branches.push(plan);
        }
        Ok(branches)
    }
}

impl<'db> InnerIntersectionBuilder<'db> {
    fn plan_indexed_protocol_complement(
        &self,
        db: &'db dyn Db,
        protocol_elements: &[Type<'db>],
        max_alternatives: usize,
    ) -> Result<Option<InnerIndexedProtocolComplementPlan<'db>>, ()> {
        let mut unchanged = false;
        let mut exceeded_limit = false;
        let mut best_alternative_count = usize::MAX;
        let mut best_alternatives = Vec::new();

        for (positive_index, existing_positive) in self.positive.iter().enumerate() {
            match plan_indexed_protocol_complement(
                db,
                *existing_positive,
                protocol_elements,
                max_alternatives,
            ) {
                TupleProtocolComplementPlan::NotApplicable => continue,
                TupleProtocolComplementPlan::ExceedsLimit => exceeded_limit = true,
                TupleProtocolComplementPlan::Unchanged => unchanged = true,
                TupleProtocolComplementPlan::Eliminated => {
                    return Ok(Some(InnerIndexedProtocolComplementPlan::Eliminated));
                }
                TupleProtocolComplementPlan::Alternatives(tuple_changes) => {
                    match tuple_changes.len().cmp(&best_alternative_count) {
                        std::cmp::Ordering::Less => {
                            best_alternative_count = tuple_changes.len();
                            best_alternatives.clear();
                            best_alternatives.push((positive_index, tuple_changes));
                        }
                        std::cmp::Ordering::Equal => {
                            best_alternatives.push((positive_index, tuple_changes));
                        }
                        std::cmp::Ordering::Greater => {}
                    }
                }
            }
        }

        if unchanged {
            return Ok(Some(InnerIndexedProtocolComplementPlan::Unchanged));
        }
        if !best_alternatives.is_empty() {
            let mut combined = vec![Vec::new()];
            for (positive_index, tuple_changes) in best_alternatives {
                if combined.len().saturating_mul(tuple_changes.len()) > max_alternatives {
                    return Err(());
                }
                combined = combined
                    .into_iter()
                    .flat_map(|alternative| {
                        tuple_changes.iter().map(move |(element_index, remaining)| {
                            let mut expanded = alternative.clone();
                            expanded.push((positive_index, *element_index, *remaining));
                            expanded
                        })
                    })
                    .collect();
            }
            return Ok(Some(InnerIndexedProtocolComplementPlan::Alternatives {
                tuple_changes: combined,
            }));
        }
        if exceeded_limit {
            return Err(());
        }
        Ok(None)
    }

    /// Plan all finite indexed protocol complements against the original positive tuple types.
    ///
    /// Combining the sparse alternatives before materialization makes the result independent of
    /// the order in which negative protocols were added.
    fn plan_indexed_protocol_complements(
        &self,
        db: &'db dyn Db,
        protocols: &[IndexedProtocolConstraint<'db>],
        max_alternatives: usize,
    ) -> Result<Option<InnerIndexedProtocolComplementsPlan<'db>>, ()> {
        let mut handled_protocols = FxOrderSet::default();
        let mut plans = Vec::new();

        for constraint in protocols {
            if !self.negative.contains(&constraint.protocol) {
                continue;
            }
            let Some(plan) =
                self.plan_indexed_protocol_complement(db, &constraint.elements, max_alternatives)?
            else {
                continue;
            };
            handled_protocols.insert(constraint.protocol);

            match plan {
                InnerIndexedProtocolComplementPlan::Eliminated => {
                    return Ok(Some(InnerIndexedProtocolComplementsPlan {
                        handled_protocols,
                        alternatives: Vec::new(),
                    }));
                }
                InnerIndexedProtocolComplementPlan::Unchanged => {}
                InnerIndexedProtocolComplementPlan::Alternatives { tuple_changes } => {
                    plans.push(tuple_changes);
                }
            }
        }

        if handled_protocols.is_empty() {
            return Ok(None);
        }

        let mut alternatives = vec![Vec::new()];
        for tuple_changes in plans {
            if alternatives.len().saturating_mul(tuple_changes.len()) > max_alternatives {
                return Err(());
            }
            alternatives = alternatives
                .into_iter()
                .flat_map(|alternative| {
                    tuple_changes.iter().map(move |tuple_changes| {
                        let mut expanded = alternative.clone();
                        expanded.extend(tuple_changes.iter().copied());
                        expanded
                    })
                })
                .collect();
        }

        let alternatives = alternatives
            .into_iter()
            .filter_map(|changes| self.plan_tuple_replacements(db, changes))
            .collect();
        Ok(Some(InnerIndexedProtocolComplementsPlan {
            handled_protocols,
            alternatives,
        }))
    }

    fn plan_tuple_replacements(
        &self,
        db: &'db dyn Db,
        changes: Vec<(usize, usize, Type<'db>)>,
    ) -> Option<Vec<TupleReplacementPlan<'db>>> {
        let mut replacements = FxOrderMap::<usize, Vec<Type<'db>>>::default();
        for (positive_index, element_index, remaining_element) in changes {
            let elements = replacements.entry(positive_index).or_insert_with(|| {
                let Type::NominalInstance(instance) = self.positive[positive_index] else {
                    return Vec::new();
                };
                instance
                    .own_tuple_spec(db)
                    .map_or_else(Vec::new, |tuple| tuple.all_elements().to_vec())
            });
            let element = *elements.get(element_index)?;
            let refined =
                build_indexed_protocol_planning_intersection(db, [element, remaining_element], []);
            if refined.is_never() {
                return None;
            }
            elements[element_index] = refined;
        }

        let mut replacements = replacements
            .into_iter()
            .map(|(positive_index, elements)| TupleReplacementPlan {
                positive_index,
                elements,
            })
            .collect::<Vec<_>>();
        replacements.sort_unstable_by_key(|replacement| replacement.positive_index);
        Some(replacements)
    }

    fn materialize_indexed_protocol_complements(
        self,
        db: &'db dyn Db,
        plan: InnerIndexedProtocolComplementsPlan<'db>,
    ) -> Vec<Self> {
        let mut alternatives = Vec::with_capacity(plan.alternatives.len());
        for replacements in plan.alternatives {
            let mut alternative = self.clone();
            for protocol in &plan.handled_protocols {
                alternative.negative.swap_remove(protocol);
            }
            for replacement in replacements.iter().rev() {
                alternative
                    .positive
                    .swap_remove_index(replacement.positive_index);
            }
            for replacement in replacements {
                alternative.add_positive(db, Type::heterogeneous_tuple(db, replacement.elements));
            }
            if !alternative.positive.contains(&Type::Never) {
                alternatives.push(alternative);
            }
        }
        alternatives
    }
}

#[cfg(test)]
mod tests {
    use super::{
        IntersectionBuilder, MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES,
        TupleProtocolComplementPlan, plan_indexed_protocol_complement,
    };
    use crate::db::tests::{TestDb, setup_db};
    use crate::types::match_pattern::exact_sequence_pattern_type;
    use crate::types::{KnownClass, Type, UnionType};

    fn exact_sequence_protocol<'db>(db: &'db TestDb, elements: &[Type<'db>]) -> Type<'db> {
        let Type::Intersection(pattern) = exact_sequence_pattern_type(db, elements.iter().copied())
        else {
            panic!("Expected exact sequence pattern to be an intersection");
        };
        *pattern
            .positive(db)
            .iter()
            .find(|positive| matches!(positive, Type::ProtocolInstance(_)))
            .expect("Expected exact sequence pattern to contain a protocol")
    }

    #[test]
    fn tuple_protocol_complement_plan_refines_each_element() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let tuple = Type::heterogeneous_tuple(&db, [element, element]);

        assert_eq!(
            plan_indexed_protocol_complement(&db, tuple, &[int, str], usize::MAX),
            TupleProtocolComplementPlan::Alternatives(vec![(0, str), (1, int)])
        );
    }

    #[test]
    fn tuple_protocol_complement_expansion_is_bounded() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES + 1;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        assert_eq!(
            plan_indexed_protocol_complement(
                &db,
                tuple,
                &vec![int; length],
                MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES,
            ),
            TupleProtocolComplementPlan::ExceedsLimit
        );
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let result = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(protocol)
            .build();
        let Type::Intersection(result) = result else {
            panic!("Expected complement beyond the limit to remain symbolic");
        };
        assert!(result.negative(&db).contains(&protocol));
    }

    #[test]
    fn tuple_protocol_complement_budget_is_shared_across_positive_union_arms() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES / 2 + 1;
        let tuple_with_str = Type::heterogeneous_tuple(
            &db,
            std::iter::repeat_n(UnionType::from_two_elements(&db, int, str), length),
        );
        let tuple_with_bytes = Type::heterogeneous_tuple(
            &db,
            std::iter::repeat_n(UnionType::from_two_elements(&db, int, bytes), length),
        );
        let tuples = UnionType::from_two_elements(&db, tuple_with_str, tuple_with_bytes);
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let negative_then_positive = IntersectionBuilder::new(&db)
            .add_negative(protocol)
            .add_positive(tuples)
            .build();
        let positive_then_negative = IntersectionBuilder::new(&db)
            .add_positive(tuples)
            .add_negative(protocol)
            .build();

        assert_eq!(negative_then_positive, positive_then_negative);
    }

    #[test]
    fn tuple_protocol_complement_expansion_is_independent_of_union_order() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES / 2 + 1;
        let tuple_with_str = Type::heterogeneous_tuple(
            &db,
            std::iter::repeat_n(UnionType::from_two_elements(&db, int, str), length),
        );
        let tuple_with_bytes = Type::heterogeneous_tuple(
            &db,
            std::iter::repeat_n(UnionType::from_two_elements(&db, int, bytes), length),
        );
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let forward = IntersectionBuilder::new(&db)
            .add_positive(UnionType::from_two_elements(
                &db,
                tuple_with_str,
                tuple_with_bytes,
            ))
            .add_negative(protocol)
            .build();
        let reverse = IntersectionBuilder::new(&db)
            .add_positive(UnionType::from_two_elements(
                &db,
                tuple_with_bytes,
                tuple_with_str,
            ))
            .add_negative(protocol)
            .build();

        for result in [forward, reverse] {
            let Type::Union(result) = result else {
                panic!("Expected the over-budget complement to remain a union");
            };
            assert_eq!(result.elements(&db).len(), 2);
            assert!(result.elements(&db).iter().all(|element| {
                let Type::Intersection(intersection) = element else {
                    return false;
                };
                intersection.negative(&db).contains(&protocol)
            }));
        }
    }

    #[test]
    fn tuple_protocol_complement_expansion_is_independent_of_negative_order() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES / 2 + 1;
        let element = UnionType::from_elements(&db, [int, str, bytes]);
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let int_protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let str_protocol = exact_sequence_protocol(&db, &vec![str; length]);

        let int_then_str = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(int_protocol)
            .add_negative(str_protocol)
            .build();
        let str_then_int = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(str_protocol)
            .add_negative(int_protocol)
            .build();

        for result in [int_then_str, str_then_int] {
            let Type::Intersection(result) = result else {
                panic!("Expected over-budget complements to remain symbolic");
            };
            assert!(result.negative(&db).contains(&int_protocol));
            assert!(result.negative(&db).contains(&str_protocol));
        }
    }

    #[test]
    fn materialized_tuple_protocol_complements_are_independent_of_negative_order() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let element = UnionType::from_elements(&db, [int, str, bytes]);
        let tuple = Type::heterogeneous_tuple(&db, [element, element]);
        let int_protocol = exact_sequence_protocol(&db, &[int, int]);
        let str_protocol = exact_sequence_protocol(&db, &[str, str]);
        let build = |first, second| {
            IntersectionBuilder::new(&db)
                .add_positive(tuple)
                .add_negative(first)
                .add_negative(second)
                .build()
        };

        assert_eq!(
            build(int_protocol, str_protocol),
            build(str_protocol, int_protocol)
        );
    }

    #[test]
    fn asymmetric_tuple_protocol_complements_are_independent_of_negative_order() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES + 1;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let narrow_protocol = exact_sequence_protocol(
            &db,
            &std::iter::once(str)
                .chain(std::iter::repeat_n(Type::object(), length - 1))
                .collect::<Vec<_>>(),
        );
        let wide_protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let narrow_then_wide = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(narrow_protocol)
            .add_negative(wide_protocol)
            .build();
        let wide_then_narrow = IntersectionBuilder::new(&db)
            .add_positive(tuple)
            .add_negative(wide_protocol)
            .add_negative(narrow_protocol)
            .build();

        for result in [narrow_then_wide, wide_then_narrow] {
            let Type::Intersection(result) = result else {
                panic!("Expected over-budget complements to remain symbolic");
            };
            assert!(result.negative(&db).contains(&narrow_protocol));
            assert!(result.negative(&db).contains(&wide_protocol));
        }
    }

    #[test]
    fn eliminated_tuple_arm_returns_complement_expansion_budget() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let wide_length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES;
        let singleton = Type::heterogeneous_tuple(&db, [int]);
        let wide = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, wide_length));
        let tuples = UnionType::from_two_elements(&db, singleton, wide);
        let singleton_protocol = exact_sequence_protocol(&db, &[int]);
        let wide_protocol = exact_sequence_protocol(&db, &vec![int; wide_length]);

        let builder = IntersectionBuilder::new(&db)
            .add_positive(tuples)
            .add_negative(singleton_protocol)
            .add_negative(wide_protocol);
        let result = builder.build();

        let Type::Union(result) = result else {
            panic!("Expected the wide tuple complement to expand, got {result:?}");
        };
        assert_eq!(
            result.elements(&db).len(),
            MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES
        );
    }

    #[test]
    fn tuple_protocol_complement_plan_is_bounded() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let zero = Type::int_literal(0);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES;
        let first_tuple = Type::heterogeneous_tuple(
            &db,
            std::iter::once(UnionType::from_two_elements(&db, int, str))
                .chain(std::iter::repeat_n(int, length - 1)),
        );
        let second_tuple = Type::heterogeneous_tuple(
            &db,
            std::iter::once(UnionType::from_two_elements(&db, int, bytes)).chain(
                std::iter::repeat_n(UnionType::from_two_elements(&db, int, str), length - 1),
            ),
        );
        let first_protocol = exact_sequence_protocol(
            &db,
            &std::iter::once(str)
                .chain(std::iter::repeat_n(zero, length - 1))
                .collect::<Vec<_>>(),
        );
        let second_protocol = exact_sequence_protocol(&db, &vec![int; length]);

        let builder = IntersectionBuilder::new(&db)
            .add_positive(first_tuple)
            .add_positive(second_tuple)
            .add_negative(first_protocol)
            .add_negative(second_protocol);
        assert!(
            builder
                .plan_indexed_protocol_complements(&builder.indexed_protocol_constraints())
                .is_ok()
        );
    }

    #[test]
    fn tuple_protocol_complement_materialization_budget_is_cumulative() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let trailing = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES;
        let first_tuple = Type::heterogeneous_tuple(
            &db,
            [int_or_str, int_or_str]
                .into_iter()
                .chain(std::iter::repeat_n(int, trailing)),
        );
        let second_tuple = Type::heterogeneous_tuple(
            &db,
            [UnionType::from_two_elements(&db, int, bytes), str]
                .into_iter()
                .chain(std::iter::repeat_n(int_or_str, trailing)),
        );
        let first_protocol = exact_sequence_protocol(
            &db,
            &std::iter::once(str)
                .chain(std::iter::repeat_n(Type::object(), trailing + 1))
                .collect::<Vec<_>>(),
        );
        let second_protocol = exact_sequence_protocol(
            &db,
            &[Type::object(), str]
                .into_iter()
                .chain(std::iter::repeat_n(int, trailing))
                .collect::<Vec<_>>(),
        );

        for [first, second] in [
            [first_protocol, second_protocol],
            [second_protocol, first_protocol],
        ] {
            let builder = IntersectionBuilder::new(&db)
                .add_positive(first_tuple)
                .add_positive(second_tuple)
                .add_negative(first)
                .add_negative(second);
            assert!(
                builder
                    .plan_indexed_protocol_complements(&builder.indexed_protocol_constraints())
                    .is_ok()
            );
        }
    }

    #[test]
    fn indexed_protocol_planning_keeps_nested_complement_symbolic() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = 12;
        let inner_tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let inner_protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let remaining = super::build_indexed_protocol_planning_intersection(
            &db,
            [inner_tuple],
            [inner_protocol],
        );

        let Type::Intersection(remaining) = remaining else {
            panic!("Expected nested tuple complement to remain symbolic");
        };
        assert!(remaining.negative(&db).contains(&inner_protocol));
    }

    #[test]
    fn same_position_nested_tuple_complements_remain_symbolic() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let element = UnionType::from_elements(&db, [int, str, bytes]);
        let length = 8;
        let inner_tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let int_protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let str_protocol = exact_sequence_protocol(&db, &vec![str; length]);
        let int_remaining =
            super::build_indexed_protocol_planning_intersection(&db, [inner_tuple], [int_protocol]);
        let str_remaining =
            super::build_indexed_protocol_planning_intersection(&db, [inner_tuple], [str_protocol]);
        let outer_tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(inner_tuple, length));
        let mut inner = super::InnerIntersectionBuilder::default();
        inner.add_positive(&db, outer_tuple);

        let replacements = inner
            .plan_tuple_replacements(&db, vec![(0, 0, int_remaining), (0, 0, str_remaining)])
            .expect("Expected nested tuple replacements to remain possible");
        let [replacement] = replacements.as_slice() else {
            panic!("Expected one outer tuple replacement");
        };
        let Type::Intersection(remaining) = replacement.elements[0] else {
            panic!("Expected merged nested tuple complements to remain symbolic");
        };
        assert!(remaining.negative(&db).contains(&int_protocol));
        assert!(remaining.negative(&db).contains(&str_protocol));
    }

    #[test]
    fn equal_cost_tuple_protocol_complements_are_order_independent() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let trailing = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES + 1;
        let first_tuple = Type::heterogeneous_tuple(
            &db,
            [int_or_str, int_or_str]
                .into_iter()
                .chain(std::iter::repeat_n(int, trailing)),
        );
        let second_tuple = Type::heterogeneous_tuple(
            &db,
            [UnionType::from_two_elements(&db, int, bytes), str]
                .into_iter()
                .chain(std::iter::repeat_n(int_or_str, trailing)),
        );
        let first_protocol = exact_sequence_protocol(
            &db,
            &std::iter::once(str)
                .chain(std::iter::repeat_n(Type::object(), trailing + 1))
                .collect::<Vec<_>>(),
        );
        let second_protocol = exact_sequence_protocol(
            &db,
            &[Type::object(), str]
                .into_iter()
                .chain(std::iter::repeat_n(int, trailing))
                .collect::<Vec<_>>(),
        );
        let build = |first, second| {
            IntersectionBuilder::new(&db)
                .add_positive(first_tuple)
                .add_positive(second_tuple)
                .add_negative(first)
                .add_negative(second)
                .build()
        };

        let first_then_second = build(first_protocol, second_protocol);
        let second_then_first = build(second_protocol, first_protocol);

        assert!(first_then_second.is_never());
        assert_eq!(first_then_second, second_then_first);
    }

    #[test]
    fn eliminating_tuple_protocol_precedes_cartesian_limit() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let element = UnionType::from_two_elements(&db, int, str);
        let length = 12;
        let tuple = Type::heterogeneous_tuple(&db, std::iter::repeat_n(element, length));
        let int_protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let str_protocol = exact_sequence_protocol(&db, &vec![str; length]);
        let object_protocol = exact_sequence_protocol(&db, &vec![Type::object(); length]);

        for protocols in [
            [int_protocol, str_protocol, object_protocol],
            [int_protocol, object_protocol, str_protocol],
            [str_protocol, int_protocol, object_protocol],
            [str_protocol, object_protocol, int_protocol],
            [object_protocol, int_protocol, str_protocol],
            [object_protocol, str_protocol, int_protocol],
        ] {
            let result = IntersectionBuilder::new(&db)
                .add_positive(tuple)
                .add_negative(protocols[0])
                .add_negative(protocols[1])
                .add_negative(protocols[2])
                .build();
            assert!(result.is_never());
        }
    }

    #[test]
    fn tuple_protocol_complement_considers_all_positive_tuples() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let length = MAX_INDEXED_PROTOCOL_COMPLEMENT_ALTERNATIVES + 1;
        let expansive = Type::heterogeneous_tuple(&db, std::iter::repeat_n(int_or_str, length));
        let disjoint = Type::heterogeneous_tuple(
            &db,
            [str, Type::object()]
                .into_iter()
                .chain(std::iter::repeat_n(int_or_str, length - 2)),
        );
        let protocol = exact_sequence_protocol(&db, &vec![int; length]);
        let build = |first, second, negative| {
            let mut builder = IntersectionBuilder::new(&db)
                .add_positive(first)
                .add_positive(second);
            if negative {
                builder = builder.add_negative(protocol);
            }
            builder.build()
        };

        let expansive_then_disjoint = build(expansive, disjoint, true);
        let disjoint_then_expansive = build(disjoint, expansive, true);

        assert!(expansive_then_disjoint.is_equivalent_to(&db, build(expansive, disjoint, false)));
        assert!(disjoint_then_expansive.is_equivalent_to(&db, build(disjoint, expansive, false)));
        for result in [expansive_then_disjoint, disjoint_then_expansive] {
            let Type::Intersection(result) = result else {
                panic!("Expected both tuple constraints to remain in an intersection");
            };
            assert!(!result.negative(&db).contains(&protocol));
        }
    }

    #[test]
    fn equal_cost_tuple_complement_bases_preserve_same_precision() {
        let db = setup_db();
        let int = KnownClass::Int.to_instance(&db);
        let str = KnownClass::Str.to_instance(&db);
        let bytes = KnownClass::Bytes.to_instance(&db);
        let int_or_str = UnionType::from_two_elements(&db, int, str);
        let first_tuple = Type::heterogeneous_tuple(&db, [int_or_str, int_or_str]);
        let second_tuple = Type::heterogeneous_tuple(
            &db,
            [UnionType::from_two_elements(&db, int, bytes), int_or_str],
        );
        let expected = Type::heterogeneous_tuple(&db, [int_or_str, str]);
        let protocol = exact_sequence_protocol(&db, &[int, int]);

        for [first, second] in [[first_tuple, second_tuple], [second_tuple, first_tuple]] {
            let result = IntersectionBuilder::new(&db)
                .add_positive(first)
                .add_positive(second)
                .add_negative(protocol)
                .build();
            assert!(result.is_assignable_to(&db, expected));
        }
    }
}
